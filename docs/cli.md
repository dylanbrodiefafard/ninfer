# NInfer CLI

`build/apps/ninfer` runs one request against one registered `.ninfer` artifact. Build NInfer and
download an artifact using the [project README](../README.md) before following this guide.

## Text input

```bash
./build/apps/ninfer models/qwen3_8_27b_nvfp4.ninfer \
  --prompt "Summarize the difference between prefill and decode." \
  --max-context 16384 \
  --max-new 256
```

Exactly one of `--prompt` and `--messages` is required.

Answer content is streamed to stdout. Reasoning, model loading (including the registered target and
canonical `weights_id`), timings, throughput, GPU memory, and speculative-decoding statistics are
written to stderr, so stdout can be redirected independently:

```bash
./build/apps/ninfer models/qwen3_8_27b_nvfp4.ninfer \
  --prompt "Return one sentence." --max-new 64 \
  > answer.txt 2> run.log
```

Thinking is enabled by default. If the chat template embedded in the loaded artifact exposes
reasoning effort, `--reasoning-effort low|medium|high|xhigh|max` selects it; omitting the option uses the
template's default. An artifact whose template does not expose effort rejects the option. Add
`--no-thinking` for direct-response prompt rendering; it cannot be combined with
`--reasoning-effort`. `--greedy` selects exact argmax decoding independently.

## Startup memory profile

The Engine selects the memory profile at startup:

- omitting `--spec` selects adaptive DFlash2 K7 with the optimized head for Qwen3.8-27B NVFP4,
  or adaptive drafting with a K3 ceiling and the full shared head for Flash-Next, or adaptive
  DSpark with a K5 ceiling for DeepSeek-V4.1-Flash, when the companion is present;
  a base artifact stays non-speculative;
- `--spec none` disables speculation; Flash-Next still validates and materializes a stored companion;
- `--spec dflash` requires the registered target's complete DFlash2 companion, and `--spec dspark`
  DeepSeek-V4.1-Flash's complete `dspark/` companion;
- a speculative backend with the full proposal head omits the optimized proposal head;
- Vision is disabled by default, omitting its weights, Vision scratch phase, and frozen
  request-transient allocation;
- `--vision` loads those allocations and enables image/video input.

The complete `.ninfer` inventory is still validated. These choices are not lazy loading: an
Engine without `--vision` rejects media and cannot enable Vision later. Qwen3.8-27B DFlash2 can be
combined with Vision when both are selected at startup. The
`--spec none` and default Vision settings produce the smallest resident profile.

## Structured messages

`--messages` accepts either a non-empty JSON message array or an object containing `messages`
and an optional `tools` array. The standard message format requires `content`; text parts must
contain a string `text`. For the DeepSeek 1214 checkpoint only, `content_blocks` is also accepted
for text parts. Consecutive user and tool messages merge their blocks first. Only if the merged
list is empty does the first user message's `content` string render as a fallback. On other roles
a `content` string takes precedence. DeepSeek joins text blocks with blank lines.
Use separate `tool` roles with `tool_call_id` for tool results; user arrays mixing native
`tool_result` blocks with text are not accepted. See the [DeepSeek frontend contract](maintainer/deepseek-v4.1-flash-artifact.md#checkpoint-frontend-profiles)
for image placeholder and grounding rules.

```json
[
  {
    "role": "system",
    "content": "Answer concisely."
  },
  {
    "role": "user",
    "content": [
      {
        "type": "image",
        "image": "examples/cli/media/visual_chart.png"
      },
      {
        "type": "text",
        "text": "Describe the chart."
      }
    ]
  }
]
```

Run message files from the repository root when they contain repository-relative media paths:

```bash
./build/apps/ninfer models/qwen3_8_27b_nvfp4.ninfer \
  --messages examples/cli/messages/image_chart.json \
  --max-context 8192 \
  --max-new 128 \
  --vision
```

Supported roles are `system`, `developer`, `user`, `assistant`, and `tool`.
System and developer messages retain their array positions; the Qwen family frontend renders both
as system-class ChatML turns rather than moving later instructions to the beginning.

Message content may be a string or an ordered array containing:

| Content type | Source field | Accepted source |
|---|---|---|
| text | `text` | string |
| image / image_url | `image` or `image_url` | local path, HTTP(S) URL, or base64 data URI |
| video / video_url | `video` or `video_url` | local path, HTTP(S) URL, or base64 data URI |

`image_url` and `video_url` may be strings or objects containing a string `url`. Assistant
history may include `reasoning_content` and `tool_calls`; a tool result uses role `tool` and
`tool_call_id`.

Current `tools` declarations enable Engine-owned constrained tool generation. Complete,
schema-validated calls are returned separately from content; CLI prints them as a
`{"tool_calls":[...]}` JSON object after streamed text. An interrupted tool envelope is
not printed as a partial executable call. Raw output remains raw token text. The schema
subset and unsupported tool-choice modes are described in `docs/serving.md`.

See [`examples/cli/`](../examples/cli/) for committed text, image, video, mixed-media, thinking,
long-decode, and long-context inputs.

## Speculative decoding

For Qwen3.8-27B, CLI startup inspects the artifact directory and enables adaptive DFlash2 with up to seven draft
tokens and the optimized proposal head when its companion is present. Otherwise speculation stays
off. `--spec none` explicitly disables it; explicit `--spec dflash` settings override the defaults.
Qwen3.8-27B NVFP4 DFlash2 supports chain windows from one to seven. Flash-Next supports K=0..7,
including root-only K0, automatic chain width K+1, and a measured per-batch-size default (K1..K3
on the primary alone, up to K5 with the expert helper) with request-local acceptance step-down. Its full shared FP8 head is used; `--lm-head-draft` and `--dflash-verify-width` are rejected.
MTP execution is disabled in the Engine,
CLI, and server. Stored MTP tensors do not enable execution or affect the cache fingerprint.
The companion is text-only internally, but a `--vision` Engine supplies it target hidden
features after Vision embedding composition and uses target MRoPE positions for verification.
`--lm-head-draft` selects the optimized proposal head and requires `--spec dflash`.

For Qwen3.8-27B DFlash2, the NVFP4 artifact must contain the appended `dflash/` objects. A fixed
draft window verifies the chain `W=k+1` for `k` in `1..7`. On RTX 5090,
`--draft-tokens 7 --adaptive-draft` is the recommendation for one to two concurrent requests
under every sampler (at C>=4 under p-less, `--draft-tokens 5` measured 1.6-4.3% higher before the
tree arm, see [K7 measurements](performance.md#dflash2-k6k7-verify-2026-09-29)): besides the chain
arms `{3..7}` it captures a packed best-first draft tree of the full window (`W=12`) for batches
of up to four requests, and learns per batch size which arm maximizes expected tokens per second
([tree arm measurements](performance.md#dflash2-best-first-tree-arm-2026-10-03)). The picker
chooses the arm after each round by `argmax E[Y(arm)] / T(arm,C,L)` (nested hop survival from
engine-global hop hazards and a per-request content factor, exponentially forgetting
least-squares round time). That is a sticky policy, not a once-per-launch latch: see
[adaptive draft length](maintainer/qwen3.6-27b-model.md#81-adaptive-draft-length). Frozen
`--draft-tokens 4` stays `{4}` plus the tree arm when adaptive.

```bash
./build/apps/ninfer out/qwen3_8_27b_nvfp4_dflash_w8.ninfer \
  --prompt "Write a short explanation of speculative decoding." \
  --max-context 16384 --max-new 512 \
  --spec dflash --draft-tokens 4 --lm-head-draft
```

`--spec dflash` on an artifact without `dflash/` fails at bind. Historical MTP measurements
remain in [performance results](performance.md); those commands do not describe current execution.
The RTX 5090 tree investigation is in
[dflash2-tree-speed.md](maintainer/dflash2-tree-speed.md).

## Common options

| Option | Meaning | Default |
|---|---|---:|
| `--max-context N` | per-sequence logical context ceiling | `2048` |
| `--kv-capacity N\|auto` | explicit shared KV capacity, or automatic sizing for the selected target (see [Context and memory](#context-and-memory)) | `auto` |
| `--kv-capacity-headroom MiB` | device memory qwen3.8-27b leaves free when sizing `--kv-capacity auto`; requires `auto` | `32` |
| `--kv-ram-capacity off\|N` | pinned host capacity in MiB for prefixes; Qwen targets also use it for live suspension and output windows up to 8192 tokens; DeepSeek-V4.1-Flash: retained lanes only, at most 16384 (8192 recommended) | `off` |
| `--kv-idle-timeout SECONDS` | Flash-Next RAM tier: evict retained idle lanes after this many seconds, except the most recently idle lane; `0` disables | `30` with Flash-Next RAM enabled; otherwise `0` |
| `--kv-idle-headroom TOKENS` | Flash-Next idle expiry stops once the expert cache can hold its flex demand plus this many tokens of KV extents (rounded up to whole extents); `0` evicts only to cover the demand; requires an enabled idle timeout | `200000` |
| `--kv-ram-system-prompts N` | Retain up to N rendered system prefixes inside the RAM budget; nonzero requires RAM capacity | `0` |
| `--kv-disk-capacity off\|N` | SSD KV prefix-cache pack-file capacity in MiB; `off` disables the tier | `off` |
| `--kv-disk-location PATH` | directory for the SSD page store; required iff `--kv-disk-capacity` is enabled | unset |
| `--kv-disk-compress off\|zstd` | zstd-1 on new GDN/hidden/cyclic writes; KV pages stay uncompressed | `off` |
| `--prefill-chunk N` | positive text-prefill chunk, in multiples of 128 | `4096` |
| `--max-new N` | requested output-token limit | `128` |
| `--device N` | CUDA device index | `0` |
| `--kv-dtype bf16\|int8\|nvfp4` | KV-cache storage | `nvfp4` |
| `--sage` | Sage3 recipe on NVFP4 KV: V is stored with one scale per (dim, 16-key block), and prompt prefill runs PV as FP4 P × FP4 V (with SmoothQ); decode and verify keep BF16 P·V on the same cache. Requires `--kv-dtype nvfp4`; excludes `--keep-frac` / `--xattn-tau` | off |
| `--keep-frac F` | Sparge prompt-prefill tile skipping on NVFP4 KV: per 128-query tile, keep the top fraction `F` `(0,1]` of 64-key tiles by mean-Q·mean-K score, plus forced leading-sink and local-window tiles. `1` is dense; decode, verify and ≤6-token chunks stay dense | `1` |
| `--xattn-tau F` | XAttention prompt-prefill block skipping on NVFP4 KV: keep the 128-key blocks covering attention mass `F` `(0,1]` once more than 8,192 keys are visible. `1` is dense; exclusive with `--keep-frac` below `1`; decode and verify stay dense | `1` |
| `--spec none\|dflash\|dspark` | explicit backend override; MTP execution is disabled; `dspark` is DeepSeek-V4.1-Flash's drafter | DFlash2 or DSpark if present, otherwise off |
| `--draft-tokens N` | DFlash2 `1..7`; DSpark `1..5` (the drafter's block; `0` selects 5) | `7` with automatic DFlash2, `5` with automatic DSpark; otherwise unset |
| `--adaptive-draft` | DeepSeek DSpark: [online K0–5 selection](#context-and-memory), bounded by `--draft-tokens`. Qwen 27B: pick the live draft arm by `E[Y]/T(arm,C,L)` (nested hop acceptance; DFlash learns engine-global hop hazards from one exploration round in 32, and tree depth hazards from every tree round; forgetting least-squares T; each captured arm measured once per batch size; 1 ms switch cost). DFlash with `--draft-tokens N` (N=5..7) captures chains `{3..N}` plus a `k=2` chain for batches of nine or more, `--draft-tokens 4` stays `{4}`; Qwen3.8 DFlash2 adds the `W=12` tree arm for batches of up to four | on with automatically selected companions; otherwise off |
| `--dflash-verify-width N` | pin the draft window's DFlash verify width (`W=k+1` chain, wider: packed tree, at most 16) for every batch size and disable the adaptive tree arm; chain-only targets require `W=k+1` | auto |
| `--dflash-p-less-draft-temperature T` | Pins the DFlash2 draft temperature `0..2` for p-less requests: drafts are drawn from the 16-candidate path-select softmax at `T` and verified against that proposal, so output stays exactly the p-less target distribution. `0` drafts greedily. Unset, the engine calibrates it online per p-less `--temperature` and draft length: every chain round scores eight candidate temperatures against the verified target distribution and the next round uses the best ([calibration](performance.md#dflash2-p-less-proposal-calibration-2026-10-03)) | calibrated |
| `--lm-head-draft` | optimized proposal head | on with automatic DFlash2; otherwise off |
| `--vision` | enable image/video input and load Vision GPU allocations | off |
| `--no-cuda-graph` | disable CUDA Graph decode | graphs on |
| `--context-checkpoints off\|on\|a,b,c` | automatic prefill ladder: `off` captures none, `on` uses the standard marks (24576, 36864, 53248, 77824, 102400, 151552), and a comma list sets custom marks. `on` and custom lists require DFlash, selected automatically or with `--spec dflash`. Marks at or above `--max-context` stay unused. Advertised freeze `F` is the committed chunk end at or past the mark, not the raw named size. Turn-rollback and turn (rewrite) checkpoints do not depend on the ladder. | `off` |
| `--ngram-table PATH` | qwen3.8-flash-next only, and required by it: the 8-bit n-gram (PLE) table file (`ngram_table.int8.bin`); other targets reject it | unset |
| `--ngram-ram-capacity off\|N` | qwen3.8-flash-next: N MiB of unlocked host RAM (records plus a 60 MB index for the real table) holding a scale-ranked subset of the n-gram table's rows, chosen and copied by a scan of the whole table during startup (with `--expert-helper-pci`, concurrently with the routed-record pass); resident rows are never read from the SSD. Startup fails when N plus the host regions startup has yet to allocate and 4096 MiB of headroom exceed `MemAvailable` or the cgroup's remaining `memory.max` (its inactive file cache counted as free), or when N exceeds what the whole table needs (49,495 MiB is the largest value the real table accepts; larger values are rejected, not clamped). The region is not locked, so host memory pressure can swap it. deepseek-v4.1-flash: N MiB of unlocked host RAM holding the Engram table's highest-ranked rows (`off` holds none). qwen3.8-27b rejects it | `off`; deepseek-v4.1-flash 4096 |
| `--prefill-mode full\|replay` | deepseek-v4.1-flash only (other targets reject it): `full` runs all 40 layers over every prompt token; `replay` selects DeepSeek's trained-for 8B-active prefill (128-token decoder SWA bounded replay), with zero or two expert helpers. Replay is opt-in pending qualification on this pruned build. Cold prompts of at most 128 tokens, 16B-active decode, verification and `score` are unchanged ([semantics](#deepseek-v41-flash-bounded-replay-prefill)) | `full` |
| `--expert-helper-pci DOMAIN:BUS:DEVICE.FUNCTION` | Experimental Flash-Next or DeepSeek-V4.1-Flash expert helper for decode, verification and prefill: one startup-selected gfx1201 R9700; requires `NINFER_ENABLE_HIP_EXPERT_HELPER=ON`; no helper by default. Repeatable once with a distinct address; two addresses resolve roles; Flash-Next refuses two-helper execution and DeepSeek runs it, unqualified, on qualifying links ([expert helper](#experimental-flash-next-expert-helper)) | unset |
| `--expert-helper-roles auto\|ordered` | With two `--expert-helper-pci` addresses only (rejected otherwise): `auto` makes the helper with the faster PCIe path hot (first address on a tie); `ordered` makes the first address hot and fails if its path is slower | `auto` with two addresses |
| `--expert-profile cal1\|code\|decomp` | Startup selector for a 1214 DeepSeek superset. `cal1` is the unchanged core; `code` adds audited +1.5 GB extras; `decomp` uses the artifact's keep of up to 320 experts per layer. Both expanded profiles require two static helpers, no flex mirrors, and full device residency at the requested KV capacity. `code` extras use Hot; `decomp` places IQ records across all three GPUs, keeps source MXFP4 records on the primary, and must fund its recorded Hot mirror floor. SSD entries are isolated by selected profile and numerical content. Restart to switch. | `code` when present, otherwise `cal1` on the superset; native keep on unprofiled artifacts |
| `--expert-pair-split ranked\|layer-balanced` | DeepSeek-V4.1-Flash with two static `--expert-helper-pci` helpers only (rejected otherwise): how startup divides the records the RTX 5090 does not hold. `ranked` keeps contiguous bands of the global hit ranking and can leave a layer with records on one helper only. `layer-balanced` keeps the same RTX 5090 records and gives each other record to the helper with less expected work in that layer, at each card's read and link rates and within both byte budgets. Restart to switch; qualification pending | `ranked` |
| `--expert-helper-margin MIB` | DeepSeek-V4.1-Flash with two static `--expert-helper-pci` helpers only (rejected otherwise): MiB of each R9700's record budget that startup leaves unallocated, 64 to 512, beside the reserve it measures for everything but records. A smaller value makes room for a larger pack and can change the placement of any pack. Startup logs the value. Qualification below 512 pending | `512` |
| `--expert-primary-pins auto\|none\|FILE` | DeepSeek-V4.1-Flash decomp profile with two static helpers and no flex mirrors: the records the RTX 5090 must own. `none` lets an R9700 own any record whose codecs have R9700 kernels, and FILE pins the listed `layer:source` records (one per line, `#` comments). `auto` pins the source MXFP4 records of a pack without per-record codecs, and nothing in a pack with them. Qualification pending | `auto` |
| `--expert-placement-counts SHA256:FILE` | DeepSeek-V4.1-Flash decomp profile only: places the experts by the route counts in FILE instead of the compiled ones. FILE must have the given SHA-256, in lowercase, and exactly one `layer:source count` line for each expert of the pack; `#` starts a comment line. Which GPU runs an expert changes the rounding of its result, so greedy output can differ between counts. Qualification pending | compiled counts |
| `--expert-flex-mirrors` | Unqualified DeepSeek-V4.1-Flash experiment with static helpers or the adaptive pair candidate: mirror hot helper-owned records on the RTX 5090 in wholly unreserved 65,536-token KV extents. Requires at least one extent and a compatible helper record. KV takes an extent back before reservation, without moving the durable copy. Decode and verification can use the mirrors, not prefill. Other targets reject this flag | off |
| `--expert-residency static\|adaptive` | `static` keeps the startup placement. `adaptive` requires a HIP-enabled build and moves same-class records at settled boundaries by decayed decode/verification routed-set lookups. Flash-Next requires a helper and adds 8 empty host slots per codec ([design](maintainer/qwen3.8-flash-next-adaptive-residency.md#17-stage-rm-runtime-movement-between-the-5090-the-r9700-and-host-ram)). DeepSeek's zero- and one-helper layouts exchange host records with either GPU and add 4 empty host slots per codec pair (8 classes). With a helper the host pool is registered with HIP. The two-helper candidate stages exchanges through pinned RAM and is not yet hardware-qualified | `static` |
| `--expert-residency-half-life LOOKUPS` | adaptive only: routed-set lookups over which a record's rate decays by half; the re-move guard is a quarter of it | Flash-Next `33554432`; DeepSeek `1048576` |
| `--expert-residency-hysteresis RATIO` | adaptive only: an exchange needs the promoted record's rate at least `RATIO` times the demoted one's (plus 16 lookups); at least 1 | `1.25` |
| `--expert-residency-gen5-rate N` | adaptive only: 5090 <-> RAM exchanges started per settled boundary (0 stops them) | `1` |
| `--expert-residency-x4-rate N` | adaptive with a helper only: exchanges touching the helper started per settled boundary (0 stops them) | `1` |
| `--expert-residency-gate on\|off` | Flash-Next adaptive only: with `on`, start 5090 <-> helper exchanges only while the helper's busy time exceeds the 5090's by 5%. Rejected for DeepSeek, which uses its own movement policy | `on` |
| `--expert-route-profile PATH` | Flash-Next and DeepSeek-V4.1-Flash: keep a history of cumulative decode/verify routed-set snapshots in a per-start directory beside `PATH`; see [format and collection](serving.md#speculation-and-route-telemetry) | unset |
| `--speculation-log PATH` | Flash-Next DFlash2 or DeepSeek-V4.1-Flash DSpark: append numeric lane-round, batch-timing and request statistics as JSONL to a regular file (not a symlink); see [format and collection](serving.md#speculation-and-route-telemetry) | unset |
| `--qsa-select-budget 512\|1024\|2048` | qwen3.8-flash-next only: complete four-token QSA blocks each query attends to beyond its tail | `512` |
| `--expert-prefill-activation a8\|a16` | qwen3.8-flash-next only: activations of the routed experts in prefill. `a8` quantizes each expert input row to E4M3 with an FP32 row scale on both cards (and sends the helper half the activation bytes); `a16` keeps BF16. A8 is faster with higher measured mean KL (see the Flash-Next plan). Dense prefill, decode, and verification stay A16. Other targets reject it | `a8` |
| `--capture-context-checkpoint` | pin the current resume frontier `E` on an exact-hit / decode-only request (the same one-slot turn-rollback head automatic occupy-append already writes). A fresh one-shot run has `E == 0`, so this is a no-op unless a retained lane already exists in the process. | off |
| `--no-thinking` | disable thinking in prompt rendering | thinking on |
| `--reasoning-effort low\|medium\|high\|xhigh\|max` | select an effort the loaded model exposes (Qwen3.6-family templates: low, medium, xhigh; DeepSeek-V4.1-Flash: low and medium map to budget 50, high and xhigh to 75, max to 100) | template default |
| `--greedy` | exact argmax decoding | off |
| `--no-p-less-sampling` | opt out of p-less and use top-p/top-k/min-p/penalties | p-less on |
| `--temperature F` | sampling temperature override | `1.5` with p-less; otherwise registered model/mode default |
| `--top-p F` | nucleus-threshold override | registered model/mode default |
| `--top-k N` | top-k-threshold override | registered model/mode default |
| `--min-p F` | min-p-threshold override | registered model/mode default |
| `--presence-penalty F` | presence-penalty override | registered model/mode default |
| `--frequency-penalty F` | frequency-penalty override | registered model/mode default (`0`) |
| `--seed N` | sampling seed | `0` |

With p-less disabled, omitted sampling flags use the official general-task preset registered for
the loaded model and rendered prompt mode. The current presets are:

| Model | Prompt mode | Temperature | Top-p | Top-k | Min-p | Presence penalty |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.8-27B | thinking | `2.0` | `0.95` | `20` | `0` | `0` |
| Qwen3.8-27B | non-thinking | `2.0` | `0.80` | `20` | `0` | `0` |

Frequency penalty is `0` in every registered preset. Qwen's separate precise-coding recommendation
is task-specific and is therefore an explicit override rather than an inferred Engine default.

P-less is the default process/request truncation mode, with temperature `1.5` unless overridden. It keeps
temperature and seed, ignores top-p, top-k, min-p, and presence/frequency penalties, and writes a
one-time warning on stderr. Ignored parameters must still satisfy their normal input ranges.
`--no-p-less-sampling` opts into the registered production sampler. Combined with `--greedy`,
p-less remains exact argmax. During thinking, p-less also exits a generated token-id
square: the least period p in [32, 2048] such that the last 2p generated ids match with
Hamming distance at most 2p/512 (so p<256 is exact identity). The continuation is excluded
from the already-computed typical set V (renormalized V without that atom, or the in-domain
runner-up when V is that singleton). This is not a `suppressed_tokens` member and does not
rebuild L. It does not detect duplicate tool calls across requests and does not alter tool-call
content. There is no CLI flag. P-less membership is `p_v ≥ max(L·exp(-2ε/T), 1/M)` with
`ε = 1/16` (first-order softmax perturbation of the logits) and `M = 1024`; L is the
unperturbed collision probability, and an empty set falls back to the eligible mode.
Under DFlash2,
p-less applies at every hop (block verification over the chain with the recorded draft `q`;
DFlash2 drafts are sampled at the calibrated or pinned `--dflash-p-less-draft-temperature`) and to the bonus after a full
accept. The cycle exclusion applies only to the first hop's next-token decision; later hops use
their unmodified p-less candidate sets. Temperature zero remains greedy at every hop.
The reasoning terminator (including split-token forms) and model stop tokens are never
cycle exclusions. This policy does not impose a maximum reasoning length.

With declared tools, the answer's free-text grammar excludes orphan `</invoke>`,
`</parameter>`, `</function>`, and `</tool_call>` strings outside valid call envelopes.
Actual call framing and literal XML inside schema-valid arguments remain allowed.
Reasoning excludes `<tool_call>` so a real call must follow `</think>`; ordinary reasoning
and tools-off/raw output remain allowed. This is a sampling-domain constraint,
not response-text deletion or an automatic retry.

With declared tools, Engine separately withholds a batch that repeats a cycle with identical
calls and unchanged associated results. Two cycles require repeated reasoning; three do not. A
one-time polling nudge lets the model affirm a repeat while an ordinary retry remains. Without
a forced reasoning close, a matching six-cycle proof or an unnudged matching proof after both
ordinary retries triggers one final text-only attempt with no tool calls. Rejected calls
are not printed or executed, and already printed reasoning and prose are not retracted.
For text-only thinking requests, twenty cycle exclusions in one attempt can trigger a reasoning
retry. Alternatively, three non-overlapping occurrences of the same exact 256-token reasoning passage must
appear in the current generated attempt, and repeated passages must cover at least 4,096
distinct redundant tokens. Overlapping windows count those tokens only once. This is a
repetition-evidence threshold, not a 4,096-token reasoning limit. The occurrences need not
have a fixed separation,
so changing words elsewhere in a multi-paragraph loop does not hide the repeated passage.
Tokens containing only ASCII digits compare as one class; hashes locate candidates and exact
comparison of the resulting token classes confirms them. Two copies alone do not trigger a retry.
The retry omits the failed generation and adds an engine notice or rejected-call feedback. A
first polling nudge appends feedback without dropping historical reasoning. Reasoning-backed
retries and terminal escalation remove the selected cycle's historical reasoning, leaving earlier
reasoning, original user content and actual tool results subject to the native render. The nudge
can reuse a matching turn checkpoint and prefill just the suffix; edited retries may need to
prefill from an older continuation or from scratch. Ordinary recovery
allows two ordinary retries, plus at most one capped tool-loop nudge and one terminal tool-free
attempt. Each replacement starts with the original output allowance minus tokens already
published as answer text, answer scores, or tool calls. Reasoning streams as it becomes available
and a failed attempt's reasoning is refunded even if streamed. The replacement must fit context
and obtain its KV reservation at that size. Exhaustion is a request error, not an engine shutdown.
Raw output and media inputs do not use these internal retries. See the serving reference
for the detector's conservative scope and recovery usage fields.

`--thinking-token-budget N` sets an optional positive uint32 cap on newly committed reasoning
body tokens in the current attempt. Historical input and framing do not count. KV suspension
preserves the count. A retry starts with a fresh thinking cap if it permits reasoning. Reasoning
refunded from the allowance still counts toward completion usage; already streamed output cannot
be taken back. Parsed thinking output is
required. Caller stops and cancellation still terminate the request; a concurrent length finish
wins over the cap intervention. At the cap, a detected reasoning
cycle or any committed cycle exclusion in the attempt prefers a funded ordinary clean retry over
forcing the native close. After a forced close, the request preserves published analysis and
disables ordinary clean retries. A selected tool-cycle intervention first nudges with tools still
enabled but no fresh reasoning. If the replacement repeats and the proof does not allow the call
to publish as an affirmed poll, the terminal tool-free attempt is the last resort. Cycle escape
and framing repair remain active.
Omitting the option leaves reasoning unlimited within the total output/context budget.

Repeat `--stop-token-id`, `--stop`, or `--reasoning-stop` to add stop conditions. Use
`--raw-output` to expose the frontend's raw output stream and `--print-token-ids` to include
generated token IDs in diagnostics. During structured Qwen output, registered model stop tokens
are excluded from sampling while reasoning is open and after the reasoning terminator until
non-whitespace answer content begins. This prevents a response from ending inside reasoning or
with an empty post-reasoning answer. For tools-enabled prompts, they are also excluded while a
`<tool_call>` opener is ambiguous or a tool call is incomplete, and become eligible after the
matching `</tool_call>`. A speculative round sampled with those tokens excluded commits only
through the first completing `</tool_call>`; the next round can then stop. Other caller-added stop
conditions remain active, and raw output does not apply this structured-output guard.

Run `./build/apps/ninfer --help` for the exact option contract.

### Experimental Flash-Next expert helper

`--expert-helper-pci 0000:13:00.0` selects a full PCI address (four hex domain digits, two bus,
two device, one function; device 00–1f and function 0–7), normalized to lowercase. Empty,
malformed or abbreviated addresses are rejected. The option may be repeated once with a distinct
address; a duplicate or a third address is rejected. With two addresses, startup validation
resolves the helpers' roles from sysfs before loading the model or allocating any device state:
`--expert-helper-roles auto` (the default) makes the helper whose PCIe path to its root port has
the faster slowest link (maximum speed × trained width) hot and, on a tie, the first address;
`ordered` makes the first address hot and fails startup if its path is slower. Flash-Next then
places and uploads both banks before refusing execution. DeepSeek requires independent paths
of at least Gen4 x8 hot and Gen4 x4 cold capacity (and a Gen4 x8 path for the primary), checked before creating a device context or
uploading either bank, and then runs the pair; that execution is not yet hardware-qualified.
`--expert-helper-roles` is rejected with fewer than two addresses, `auto` included. Only
`qwen3.8-flash-next` and `deepseek-v4.1-flash` accept the options;
OFF builds report that `NINFER_ENABLE_HIP_EXPERT_HELPER=ON` is required. Use the
[dual-card build](maintainer/code-quality.md#opt-in-dual-card-development-container); the default
CUDA-only build and execution remain unchanged.

Dual-card runs need `ROCR_VISIBLE_DEVICES=<R9700 ROCm UUID>` (the `Uuid` of the `gfx1201` agent
in `rocminfo`) and `HIP_VISIBLE_DEVICES=0` in the environment: the HIP runtime also honors
`CUDA_VISIBLE_DEVICES` as its device filter, so a `CUDA_VISIBLE_DEVICES` that selects the NVIDIA
primary hides the R9700 unless `HIP_VISIBLE_DEVICES` is set, and startup then fails naming this
cause. The dual-card container script sets both.

The helper computes its resident experts in decode, verification and prefill. The startup subset
comes from a compiled routing profile and stays fixed in static mode. Flash-Next prefill sends
routed-expert activations in the
`--expert-prefill-activation` form (E4M3 rows with FP32 scales by default). Idle KV extents lent to the primary's
expert cache hold host-tail experts and mirrors (copies) of helper F3 experts in one pool ranked
by value: a tail expert's live count is weighted 10 at one active request, falling to 1 at eight
or more, and a mirror's count is unweighted. Background refill places mirrors from live decode
counts and lets either class replace a less valuable one; a decode/verification route of a
mirrored expert runs on the RTX 5090 instead. KV takes the lowest extents back first, whatever
they hold, so both classes shrink as the KV pool fills. KV/cache pressure does not itself change
helper ownership; adaptive residency can change it based on live lookups.
DeepSeek's static pair prices the unequal links when choosing durable owners from a
recency-weighted served prior. Each helper fills its usable bank slack with remote records
ranked by expected decode service relieved at the durable owner per encoded byte. In each
layer of decode or verification,
all columns that route to a distinct expert use exactly one eligible GPU. The partition uses
actual record and compact-packet counts to minimize the predicted slowest branch over the
durable assignment and ranked single-direction moves. DeepSeek's adaptive pair seeds from the
same prior and can exchange durable records and mirror them on the peer bank. With
`--expert-flex-mirrors`, static helpers or the adaptive pair can also mirror records in wholly
unreserved primary KV extents. Prefill uses durable records only. `--expert-route-profile PATH`
writes statistics and is **not** a helper placement input flag. The pair plans from live usable
VRAM on all three devices, so even static ownership and mirrors can differ between starts with
identical flags if the available budgets differ. There is no runtime profile JSON sidecar.
Startup verifies byte-preserving uploads and a cross-device nonce before readiness;
missing/unsupported devices, allocation, registration or exchange errors fail startup without
CUDA-only fallback. Startup sizes the helper's expert bank
from the R9700 memory its own allocations and a no-work run of every helper kernel take, and
fails when another process frees R9700 memory during that measurement; start the helper on an
otherwise idle R9700. The first prefill and each wider decode round log `expert-helper
service-vram` with the R9700's free memory. Helper errors after launch poison the round/Engine
rather than licensing results or retrying on CUDA.

Host overhead includes the record pass's 192 MiB of read slots (released after startup), the prefill mailbox ring
(about 81 MiB for 4,096 columns), and decode mailboxes sized to the configured round and split
capacities. Helper memory is reported separately; its CUDA panels are already included in
workspace. Shared experts, routing, the proposal head and n-gram processing remain on the RTX
5090. The helper rounds its FP32 sum to BF16 on export; the primary widens that value for the
FP32 join, and Flash-Next rounds the joined sum to BF16 before injection. The split changes
reduction association. Dispatch among mirrors and adaptive residency can change which experts
contribute to a helper partial. Bitwise equivalence across modes is not promised, and with the
helper a repeated greedy request can produce different output after earlier traffic. Helper inference and speed qualification are pending; this flag is experimental, not a
recommendation or a qualified performance result.

## Context and memory

The Qwen models have a native context limit of 262,144 tokens. The practical allocation on one
RTX 5090 depends on the artifact, media workload, output budget, and KV-cache type.
NVFP4 KV is the default and recommended storage. BF16 and INT8 remain available for explicit
numerical comparisons and diagnostics. The prepared prompt must fit
`--max-context`; generation stops at the remaining context capacity when necessary.

DeepSeek-V4.1-Flash caps `--max-context` at 1,048,576 tokens and `--kv-capacity` at 3,000,000
shared tokens. The model defines its KV and state formats, so `--kv-dtype` accepts only its
default `nvfp4`, which selects nothing for DeepSeek; `bf16` and `int8` are rejected. Auto reserves one max
context rounded up to 64-token pages for each lane (one lane in the CLI). In
[`ninfer-serve`](serving.md#execution-behavior), DeepSeek allows `--max-concurrency 1..16`;
Qwen remains at `1..12`. If the total exceeds 46,875 pages (3,000,000 tokens), choose an
explicit pool from `--max-context` through 3,000,000, or lower concurrency or context. An explicit
pool is rounded up once to 64-token pages. DeepSeek admits requests only when it can reserve their
output through completion.

Adaptive DSpark picks one arm in K0–5 (bounded by `--draft-tokens`) for the current decode
batch. It predicts published tokens from law-specific hop acceptance and each row's own output
limit and KV reservation, and divides by the measured round-time estimate for the batch size and
context length. The December 14 1017 pair measurements supply shared startup timing and hazard
priors for both checkpoints, not fixed arm choices or live regression samples. Live observations
come from the running checkpoint and placement. Only clean, settled rounds train timing;
rounds that prepare graphs, overlap KV copies or clamp an extent are excluded.
Uniform probes train shared hop hazards; adjacent probes refresh timing without training those
hazards. Each row drafts only its funded extent. Dense projections and the drafter still cover
padding columns; the router skips them only without helpers. Mask clamps and partly published
walks do not count as acceptance observations. An explicit `--spec dspark --draft-tokens N`
without `--adaptive-draft` keeps fixed K1–5, subject to the same row limits. The 1214 pair's
adaptive performance must be qualified on the native base and DSpark companion.
A request that allows prefix reuse leaves its lane retained at the exact state of its prompt and
output; a later prompt that extends exactly those tokens by at least one token prefills only the
extension. The lane also keeps a turn checkpoint at the end of its prompt's last message,
before the generation header, so a prompt that keeps the messages but not the reply (another message
after a cancelled reply, a re-rendered reply, dropped reasoning, a regenerated reply) prefills from
there; one that diverges earlier runs cold. A token prompt's checkpoint lies before its last token. Draft-temperature
calibration starts fresh on every request. A same-sampling-law append at the exact frontier carries
one quarter of the preceding turn's hazard evidence; checkpoint and system-prefix reuse carry none.
The RAM tier is opt-in: `--kv-ram-capacity N` (8192 MiB recommended, at most 16384) stores a
retained lane in pinned host RAM before admission releases it, and a later prompt that extends its
frontier or turn checkpoint restores it exactly; `--kv-disk-capacity` and `--kv-disk-location` add
the SSD tier behind it ([serving](serving.md#execution-behavior)). DeepSeek SSD directories from
before continuation layout 2 are incompatible, even with `--spec none` or fixed K. Set
`--kv-disk-location` to a separate new directory and keep the old one for rollback.
`--kv-ram-system-prompts N` keeps up to N RAM-only system-prefix entries, so a new conversation
that shares only the system turn and tools prefills only its own turns. `--kv-idle-timeout` and
`--kv-idle-headroom` are rejected.

**qwen3.8-27b.** `--kv-capacity N` controls the shared physical Main Text KV pool independently
and is rounded up to the 64-token page size. `--kv-capacity auto` loads the selected weights,
measures the remaining GPU memory, and chooses the largest legal page capacity for the complete
runtime layout. This includes the selected speculative backend, fixed sequence state, workspace, Vision
request transient, and CUDA Graph allowance, while leaving `--kv-capacity-headroom` MiB (default 32)
unallocated. The Engine allocates all device memory at startup, so the default only covers
driver-side growth such as lazy per-kernel local memory; raise it when a desktop or another process
uses the same GPU. A startup failure in automatic mode names this option. It does not probe allocations or resize the pool at request time. Omitting `--kv-capacity` selects automatic sizing in both CLI and server. The 32 MiB default
headroom is intended for a dedicated headless GPU. Desktop display and concurrent GPU loads have
not been qualified; increase the headroom for their peak memory use.
The startup log's `slack` includes the automatic `headroom`; they are not separate deductions.
`graphs` reports measured GPU usage / planned allowance; the measurement is a device-wide free-memory
delta, so other processes on the GPU can move it, and it does not fail startup. Ordinary graphs budget
`min(12n, 24+6n)` MiB and DFlash2 budgets `16+4.75n` MiB for `n` `(draft length, batch size, topology)`
executables (244 MiB for adaptive drafting up to seven tokens and four-way concurrency). All graphs are prepared at startup; changing adaptive draft length or
processing a full prefill chunk uses the already reserved runtime storage.
**qwen3.8-flash-next.** The second registered identity, `qwen3.8-flash-next/f3-fp8-nvfp4`, keeps
its routed experts in pinned host memory (about 50 GB; a load needs at least 70 GB of free host
RAM) behind a VRAM expert cache, and requires `--ngram-table`. With `--expert-helper-pci` the host
keeps only the tail records neither GPU holds (about 6 GB at `--kv-capacity 800000`, more as the
capacity grows), so that load needs the tail plus `--kv-ram-capacity` and about 5 GB of other host
state instead of 70 GB. Mirrors in spare GPU slots add no records to the host store; one reusable
2 MB staging buffer serves refills from the helper bank. The KV pool is the QSA attention state
of all requests: `--kv-dtype nvfp4` (default, about 11.4 KiB per token) or `bf16` (about
28.6 KiB); `--kv-capacity N` shares N tokens among the lanes and `auto` reserves
`--max-concurrency` × `--max-context` tokens. The expert cache takes every byte left after the
weights, that pool and the Program's activations and workspace. Primary-only startup budgets a
1 GiB reserve for graphs and runtime (prefill streaming windows borrow cache slots). With the
helper, the RTX 5090 uploads the configured graphs first and leaves 32 MiB of runtime slack
before sizing its pinned expert pool, so more lanes or wider draft arms leave less expert cache;
the R9700 separately measures its non-record VRAM and adds its upload checksums and 32 MiB
of headroom. Both modes also leave the VRAM that mapping pinned host memory takes, about 2 MiB per GiB of `--kv-ram-capacity` and of the per-lane checkpoint images
(and, with the helper, of the host-resident expert tail). `--kv-capacity-headroom` does not apply. On top of that,
the pool lends the cache its unreserved pages in extents of 244 NVFP4 pages (15,616 tokens, 84 expert records) or 122 BF16 pages, and takes an extent back before a
request maps its pages, so an `auto` pool sized for every lane's whole context costs the cache only
what requests actually reserve. Allocation, growth and tier restores take the lowest free page IDs;
active pages are never compacted. Returned flex slots refill one record at a time from live cache
frequencies at settled round boundaries, hottest into the highest empty flex slot (with the expert
helper, tail records first; helper mirrors take the lowest empty slots or replace a colder
mirror). New reservations yield to prefill and the latest decode/verification round's local
demand misses: a nonzero miss count blocks new refills. Their addresses become visible only
after the transfer completes. Serve prints both parts on its KV capacity line as
`expert-cache=<own slots>+kv-lendable=<lendable pool bytes>`, the CLI as `gpu expert cache`. A prompt is processed in 16,384-token super-chunks of `--prefill-chunk`-token
steps; the super-chunk is the unit between which other requests decode and a short prompt may
start. A complete DFlash2 companion enables adaptive drafting automatically with a full shared
proposal head and a K3 ceiling, or K5 with `--expert-helper-pci`. `--spec none` disables it; `--spec dflash --draft-tokens K` fixes K
in [0,7] (the drafter's block of eight bounds it), and `--adaptive-draft` turns that value into
the ceiling. On the primary alone the default table selects K3 at batch sizes 1–2, K2 at 3–5, and
K1 at 6–12 (7 and 9–12 use the measured C8 policy), and has no K4..K7 entry, so a higher adaptive
ceiling still selects at most K3. With the expert helper its own table selects K5 at 1–3, K3 at
4–10 and K2 at 11–12. Each table runs only arms it measured; other arms run as fixed arms. Verification records, chain graphs and
drafter transfer panels are sized for the configured ceiling, so a K7 ceiling costs more device
memory (less expert cache) and startup capture than the K3 default. Only a request's own
conditional per-hop acceptance drives additional step-down: two consecutive 32-observation windows
below 55% of that width's calibration in the running placement's table trigger a step-down to the
widest measured arm that omits the failing hop, including K0 when even perfect later hops cannot
repay that placement's measured drafting cost. Acceptance moves in long stretches, so a lowered
ceiling holds 256 published rounds and then probes the earlier ceiling with fresh windows; a probe
that steps down again doubles the next hold (up to 4096 rounds), and one that survives as long as
it waited restores the 256-round hold. There is no cross-request timed exploration. The request
ceiling follows its own acceptance evidence alone; the running batch's table arm caps only the
width each round executes, so a request that shared a large batch drafts at the wider arm again
when the batch drains.
The shared width is the largest request policy window among rows eligible to draft, and every
eligible row drafts that full width: a row's unverified columns would save only their
routed-expert work, so a request's own lower ceiling only votes for the width. Output clipping
alone does not change the symmetric proposal width. Request-local policy state
survives live RAM suspension and resets for a new request. All graphs, features and draft context are funded
before sizing the expert cache. The target rejects `--lm-head-draft`, `--dflash-verify-width`, `--context-checkpoints`,
`--vision`, `--kv-dtype int8`, `--sage`, `--keep-frac`, `--xattn-tau` and `--no-cuda-graph`;
Engine scoring supports only the prefill schedule. Idle lanes retain exact continuation state:
matching current prefixes prefill only the suffix, and matching saved frontend rewrite or occupy
boundaries restore exact GDN/PLE state before suffix prefill. Other common-prefix positions are
misses, even inside a retained QSA page. The last sampled output token is not yet appended and is
therefore not part of the reusable current frontier. `--no-prefix-reuse` disables retention and
reuse. With RAM enabled, `--kv-idle-timeout SECONDS` defaults to 30. A retained lane's timer starts
when its request settles, not at admission; reuse or a disposable fork cancels the timer, and the
next idle transition restarts it. The most recently idle retained lane is exempt. Expired ordinary
lanes migrate their complete original continuation to RAM at a safe scheduler boundary, including
while the Engine has no requests; disposable idle state is released. The original stays resident
until a later boundary observes the complete copy, without stalling decoding lanes on D2H.
Failed/deferred captures keep the source and retry after a full timeout without changing idle
recency; admission preservation is not lane activity. `0` disables timeout
eviction. Explicit nonzero values require both Flash-Next and `--kv-ram-capacity`.
Expiry is demand-based and counted in whole KV extents. The flex demand is the number of
admittable F3 expert records beyond the fixed F3 slots, rounded up to extents (NVFP4: 84 records
per 15,616-token extent) and bounded by the flex region. An expired lane is captured only while
the lendable extents (those the expert cache holds, or whose pages are all free) are fewer than
the demand plus `--kv-idle-headroom TOKENS` rounded up to extents (default 200000; `0` stops as
soon as the demand is covered). Free pages below the region or inside partly mapped extents do
not count. Otherwise expired lanes stay retained, and they become evictable again at any
boundary where the condition holds; one expiry captures at a time. An explicit
`--kv-idle-headroom` requires Flash-Next and an enabled idle timeout. Startup logs the demand
(records, extents, tokens), the headroom and the flex region.
`cache_write: false` forks into independent allocations without consuming the source;
without a spare lane or secured RAM that can preserve the original, admission reports overload.
Disposable retained state is evicted before ordinary state. `--kv-ram-capacity` and the inclusive
`--kv-disk-capacity` tier retain complete QSA/GDN/PLE/tail-logit state, including active DFlash2
cyclic KV, pending features, calibration and request-local speculation policy, under the shared FIFO,
claim, exact-checkpoint and source-preservation contracts. RAM-on execution funds output windows
of at most 8192 tokens and can suspend settled continuations to secured RAM under KV pressure.
`--kv-ram-system-prompts` keeps RAM-only system anchors. Flash-Next checkpoint images use a
startup-fixed pinned slab outside the RAM-tier budget; that slab plus the RAM arena must leave
at least 4096 MiB available. SSD startup fingerprints all artifact tensors and the complete
external n-gram table, so enabling disk caching reads both once for numerical identity.

Checkpoint images live in one pinned host slab that startup allocates, prefaults, and registers
outside `--kv-ram-capacity`: each lane's turn (rewrite) checkpoint image of the GDN state
(146.8 MiB on Qwen3.8-27B, plus 40 MiB of DFlash local K/V), and with DFlash a pool of
context-checkpoint heads (the same image plus the hidden row) for prefill-ladder and
turn-rollback heads, including heads restored from the RAM or disk tier. The pool holds one
rollback head per lane plus the most ladder heads all lanes can hold at once: marks above
`--max-context` are unreachable, and a lane holding k ladder heads keeps at least the k-th mark's
tokens of the shared KV capacity. With `--context-checkpoints on`, C=3 at a 262144-token max context and
at least 454656 KV tokens gives 21 heads (3.8 GiB plus 0.5 GiB of
rewrite images); C=6 with every lane able to reach every mark doubles that to 42 heads
(7.7 GiB), while a 262144-token KV capacity bounds C=6 to 20 heads. Serve prints the slab as
`ckpt-pin=` and `ckpt-heads=` on the KV capacity line and the CLI as `checkpoint host pinned`.
Serving never allocates or frees pinned checkpoint memory; while every head is owned, an optional
capture or restored head is skipped. Startup fails with the required size when the slab would leave
less than 4096 MiB of the host's available memory. With the ladder off (the default) the pool is
one turn-rollback head per lane, and without DFlash there is no pool. With DFlash, capture copies the state into the Engine-wide device staging slot (a device-to-device copy) and drains
it to the host image on the copy stream behind later work; a restore while staging still holds that
image copies it back on the device, otherwise it costs one H2D before the suffix prefill.

With RAM capacity enabled, the Engine funds the complete prompt plus output windows of at most
8192 tokens. Eight chats with 32K output limits initially reserve at most 64K output tokens plus
prompt and speculative headroom. Each chat retains its full output limit. Windows grow as needed;
only actual KV/backing pressure can block growth or suspend a settled continuation to secured RAM.
Resume preserves output and sampling state without replay or prefill. Live images cannot be evicted
or spilled to disk. A joint completion guarantee or image credit funds every admitted identity;
finite RAM can still limit concurrency. RAM off retains full-lifetime GPU reservation.

`--kv-ram-capacity N` is a separate pinned-host budget in MiB for completed prefix bundles and secured live continuations. It is
not a token capacity, does not enlarge the GPU pool, and defaults to `off`. `N` must be a positive
decimal integer; `0` is rejected. Construction fails if the host pin cannot be allocated. The full
configured arena is prefaulted and pinned at startup, including unused capacity. Cache payload
usage excludes that unused reservation and the separate checkpoint slab; leave RAM for the
process, disk-cache metadata, and the operating system.
`--kv-disk-capacity N` is a third-tier SSD pack-file budget in MiB. It requires
`--kv-ram-capacity > 0` and `--kv-disk-location PATH`. Location without capacity is an error.
The bound covers allocated pack extents, reusable free slots, and writes in progress. Evicted
extents are reused in place; fully free segments are truncated. During Engine idle periods,
bounded defragmentation moves records from sparse packs into existing free extents and trims
free tails. Copies use at most 1 MiB per chunk, paced at least 16 ms apart, and stop when work
arrives. Both old and new extents stay within the same pack-file budget. Small index, entry, and filesystem metadata adds overhead outside
the pack-file bound. Metadata-only journal checkpoints keep the index bounded. A capture that
cannot fit without overwriting a retained or in-flight image is skipped; generation continues.
`--kv-disk-compress zstd` compresses new GDN/hidden/cyclic blobs only; KV pages are never
application-compressed. Disk is inclusive: a VRAM or RAM hit does not delete the committed SSD
generation. Equal reuse prefers VRAM, then RAM, then disk.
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
Use a separate cache directory or disable prefix reuse for a clean profile comparison. Pre-v8
locations fail startup: select a new directory and retain the old one until its contents are no
longer needed.
Orderly Engine shutdown copies active chats into the host cache, saves cache entries that are not
yet on SSD, and finishes outstanding disk writes. When disk is enabled, the same stderr progress
renderer prints `kv-disk` `copy active chats` / `save cache entries` / `finish disk writes`
counts as shutdown runs.

`--kv-ram-system-prompts N` optionally retains up to N system-prefix snapshots in the same RAM
budget. Zero disables it. A snapshot ends after the leading system/developer messages and
template-generated tool/instruction block, before the first user message; that user's content need
not match on reuse. Exact rendered tokens, positions and media identity determine a hit. Different
tool definitions or system instructions can create a distinct entry. A longer matching conversation
prefix still wins.

First-use prefill stops at the exact system boundary and copies Text/backend KV plus GDN and DFlash
state. Subsequent compute waits for that capture before overwriting state or appending inside its
last page. A system restore retains the source and updates its LRU recency. System snapshots are
protected from ordinary FIFO/disk eviction and are not written to disk. New system captures may
reclaim ordinary FIFO entries, then older system entries when their shared byte budget requires it.
N is an upper bound: captures that cannot fit or would evict an in-flight source are skipped.
Retired in-flight blocks still occupy the existing pin until their events complete.
`--no-prefix-reuse` disables use and creation; `cache_write=false` prevents new snapshots. There is
no separate RAM allocation or automatic disk fallback for these entries.

Ordinary conversation retention in host RAM is an exclusive FIFO: a bundle lives in VRAM or in this budget, not both. One long DFlash
or DFlash bundle with five context-checkpoint heads is about 6 GiB (Main+backend KV plus GDN and
DFlash cyclic heads); size the
budget accordingly. `off` still captures live-lane GDN into the startup checkpoint pool so
same-lane rollback works; other-lane restore after eviction remains a miss. Startup still
prints capacity plus `used`/`entries`. Serve `[req] done` and throughput lines print live
host-resident `kv-ram=` used bytes plus `n=` / `restores=` / `evicts=` / `drops=` / `save=` /
`load=`. When disk is enabled the same lines also print `kv-disk=` occupancy and counters. `n=` counts indexed reusable prefixes and excludes consumed entries and private live images.
`kv-ram=` counts allocator occupancy, including live-image credits and transfer-held images.
A later optional spill recaptures a reusable prefix as a new FIFO tail. RAM `save=` / `load=` are CUDA event elapsed for that request's
RAM-tier D2H capture and H2D unpack of the FIFO bundle (Main+backend KV, rewrite GDN, captured
ladder GDN/cyclic images, and the restored matched head in the same copy span; restored ladder
heads installed for later reuse copy outside it). Admission completes only after its copies land,
so it bills them itself; a capture that a deferred or failed admission rolled back counts only
toward the lifetime totals, never toward another request. Disk `save=` is spill-session wall harvested onto the
request; disk `load=` is the host wall from the first live SSD read of that
restore until the last page or state object has arrived in the pinned host window (not H2D, and not a
sum of overlapped SSD and copy clocks). Disk `h2d=` is the host wall from that last host arrival until
the restore's page and state H2D complete (extra copy time after SSD is idle, not the overlapping
first-to-last copy span). They are not admission wait, and they do not include live-lane
context-checkpoint freeze D2H or a VRAM-resident restore that unpacks already-pinned lane GDN.
`restores=` / `evicts=` / `drops=` are lifetime counters on both lines.
CLI `KV RAM events` prints lifetime captures/restores/evicts/drops plus that request's `save=` /
`load=`. CLI `KV disk events` also prints `h2d=` (post-disk H2D wall). The generation summary also prints `prefix reuse path`, `prefix reuse source`, and
`context checkpoint` (`restored:F` / `captured:F` absolute ladder or turn-rollback head frontiers). Exact-hit `--capture-context-checkpoint` uses the same `captured:F` field. Exact byte values remain on the Engine API and in the JSONL request log; set
`NINFER_KV_RAM_LOG_BYTES=1` to print those same byte counts on the human lines. A new capture may
still need to reap or evict while logged occupancy looks low, because a just-consumed copy can
occupy the pin until its CUDA event completes.

At Engine startup NInfer reserves model weights, persistent sequence state, one phase-reused
Program scratch arena, the maximum Vision request-transient buffer when Vision is enabled, and a
separate CUDA Graph driver allowance. Scratch is the maximum of the enabled Text, DFlash, and
Vision phases, not their sum. Its prefill bound uses
`min(--prefill-chunk,--max-context)`. The request-transient buffer is also frozen at startup; a
media request activates only the needed prefix and performs no project-owned device allocation or
growth.

All weight, sequence, workspace, request-transient, and graph allocations are released when the
Engine is destroyed.

## DeepSeek-V4.1-Flash bounded-replay prefill

DeepSeek-V4.1-Flash was post-trained with 8B-active prefill and 16B-active decode (technical
report, pp. 19–20). `--prefill-mode replay` selects that prefill: for longer appends the encoder
(layers 0–19) and layer 20's compression and index keys process every token; the decoder
(layers 20–39) sees only the last 128 query positions, with its sliding windows truncated there.
Full prefill is the reference code's path. Replay stays opt-in until its task quality, state and
performance are qualified on this pruned build; changing the default would require user approval.
Replay supports helper-free execution and the HIP helper pair, not a single helper. The pair runs each encoder
sub-chunk and the decoder tail in separate DMA prefill rounds using durable records only. Replay
uses the same computation as full prefill for the encoder sliding-window rings, compressor state,
Engram history and decoder global KV (layer 20's compressed rows and index keys, reused by layers
21–39). This does not imply bitwise equality across different chunk geometries or expert ownership.
Compared with full prefill, replay can change the decoder sliding-window rings over the last 128 positions,
the DSpark drafter's rings built from them, and the first sampled token. A prompt that spans several 16,384-token super-chunks leaves its last 128 tokens
to the final super-chunk. An append to a sequence that already holds positions replays its own last
128 tokens when it has at least that many, and otherwise runs the full forward over the held
decoder state. With `--kv-ram-system-prompts`, the system prefix completes its own replay at its
frontier, so the stored entry is the state the cold prefill continues from. Recovery prefills
use the same append rules, including that frontier if they start before it. Retained lanes, turn
checkpoints and RAM/SSD entries hold the replayed state; the turn checkpoint's position ends an
append, so a regenerated reply repeats the forward its cold prompt ran behind it. Expect about half the prefill work for prompts much longer than 128
tokens; the gain is smaller at a few thousand tokens, where the 128-token decoder tail still reads
the decoder's expert weights once.

## Constrained output

Use `--json-object` for an arbitrary JSON object, `--json-schema FILE` to read a JSON Schema,
or `--grammar FILE` to read an XGrammar EBNF grammar with a `root` rule. Select one constraint:

```bash
build/apps/ninfer models/qwen3_8_27b_nvfp4.ninfer --prompt 'Return a JSON object with an answer.' \
  --json-schema answer.schema.json --no-thinking --max-new 256
```

The constraint applies to answer content after reasoning, and supports CUDA Graphs and
DFlash through the same token masks used for tools. Schema assertions are enforced at decoding;
unsupported assertions are rejected at preparation rather than relaxed. Describe the desired
answer in the prompt; the schema is not added to the conversation. Tools and output constraints
cannot be combined. Stops, cancellation, or output/context limits may truncate a valid prefix;
complete JSON validity requires finishing the grammar. See the constrained-output contract in
`docs/serving.md` for the supported schema subset and HTTP triggers.

Schema assertion numbers must preserve their decimal source value when parsed. The CLI rejects
inexact values in a messages file's tool schemas and in `--json-schema` input, reporting the
schema location; exact integer literals are retained.
