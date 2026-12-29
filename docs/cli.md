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
reasoning effort, `--reasoning-effort low|medium|high|xhigh|max` selects one of the efforts it
names (the Qwen3.8 effort template: low, medium, xhigh; Qwen4: low, high, xhigh; mistral5-nano:
low, high, max); omitting the option uses the template's default. An artifact whose template does
not expose effort rejects the option. Add `--no-thinking` for direct-response prompt rendering; it
cannot be combined with `--reasoning-effort`, and mistral5-nano, whose format cannot disable
reasoning, rejects it. `--greedy` selects exact argmax decoding independently.

## Startup memory profile

GPU residency is frozen when the Engine starts:

- omitting `--spec` selects adaptive DFlash2 K7 with the optimized head for Qwen3.8-27B NVFP4,
  or adaptive drafting with a K3 ceiling and the full shared head for Flash-Next and
  Qwen4-35B-A3B, when the companion is present;
  a base artifact stays non-speculative;
- omitting `--spec` selects mistral5-nano's MTP drafter, adaptive with a K3 ceiling, when its
  artifact holds the MTP head;
- `--spec none` disables speculation; Flash-Next still validates and materializes a stored companion;
- `--spec dflash` requires the registered target's complete DFlash2 companion;
- `--spec mtp` selects mistral5-nano's MTP head, the only backend besides `none` that identity
  accepts; every other target rejects it;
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
and an optional `tools` array.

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
including root-only K0 and automatic chain width K+1. On the primary alone, adaptive drafting
uses the FX1 table: K3 at compact C1–C2, K2 at C3–C5 and K1 at C6–C12. With the expert helper,
the online picker runs up to K7 at compact C1–C2 and K5 at C3–C12. Flash-Next uses the full
shared FP8 head; `--lm-head-draft` and `--dflash-verify-width` are rejected. With its companion,
Qwen4-35B-A3B defaults to adaptive DFlash2 through K7 and uses the full shared proposal head. K0
verifies only the root. The chain controller learns the cost of each batch shape and the accepted
prefix of each request.
MTP execution is disabled for the Qwen targets in the Engine, CLI, and server; their stored MTP
tensors do not enable execution or affect the cache fingerprint.

Mistral 5 Nano uses its MTP head when present (`--spec mtp`, selected by default): one layer
applied up to three times. `--draft-tokens N` sets the ceiling in 0..3, where 0 selects 3. Adaptive
MTP (`--adaptive-draft`, the default) chooses K0 through that ceiling. Draft steps use greedy
proposals from the NVFP4 output-head copy. Verification uses the BF16 head and one-hot proposals
under every sampler. A round holds at most 48 packed columns (requests times drafts plus one), so a
round of 13 to 16 requests drafts at most two tokens and one of 17 to 24 at most one: fixed and
adaptive drafting both lower their count for that round. Nano rejects `--lm-head-draft` and the DFlash options.

On these two models the [chain controller](maintainer/concurrent-inference-architecture.md#adaptive-chain-width)
selects one width per compact batch. A K0 round still verifies the root, so the speculative
allocation stays in place.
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
engine-global hop hazards and each request's own hazard evidence, and round time from
exponentially forgetting least squares per batch size, with unmeasured arms predicted by a line
in verify tokens). That is a sticky policy, not a once-per-launch latch: see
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
| `--kv-capacity N\|auto` | explicit shared Main Text KV capacity, or automatic sizing from remaining GPU memory | `auto` |
| `--kv-capacity-headroom MiB` | device memory `--kv-capacity auto` leaves free; requires `auto` | `32` |
| `--kv-ram-capacity off\|N` | pinned host capacity in MiB for prefixes and live suspension; enables output windows up to 8192 tokens | `off` |
| `--kv-idle-timeout SECONDS` | paged-Program identities (Flash-Next, Qwen4-35B-A3B, mistral5-nano) with a RAM tier: evict retained idle lanes after this many seconds, except the most recently idle lane; `0` disables | `30` with such an identity's RAM tier enabled; otherwise `0` |
| `--kv-idle-headroom TOKENS` | paged-Program idle expiry stops once the expert cache can hold its flex demand (zero on Qwen4-35B-A3B) plus this many tokens of KV extents (rounded up to whole extents); `0` evicts only to cover the demand; requires an enabled idle timeout | `200000`; `0` for mistral5-nano with `--expert-helper-pci`, whose cache measures its demand |
| `--kv-idle-timeout-tool SECONDS` | paged-Program identities: the idle timeout of a lane whose last reply ended with a tool call, while the expert floor is met; requires an enabled idle timeout | `60`, or `--kv-idle-timeout` if longer, for mistral5-nano with `--expert-helper-pci`; otherwise `--kv-idle-timeout` |
| `--kv-expert-floor TOKENS` | paged-Program identities: KV tokens (rounded up to whole extents) kept free for the expert cache; while fewer are free, every idle lane but the most recent leaves after `--kv-idle-floor-timeout`, whatever the cache's demand; `0` disables; requires an enabled idle timeout | `522240` for mistral5-nano with `--expert-helper-pci`; otherwise `0` |
| `--kv-idle-floor-timeout SECONDS` | the idle timeout below the expert floor; at most the other two | `15`, or the shortest of the other two |
| `--kv-ram-system-prompts N` | Retain up to N rendered system prefixes inside the RAM budget; nonzero requires RAM capacity | `0` |
| `--kv-disk-capacity off\|N` | SSD KV prefix-cache pack-file capacity in MiB; `off` disables the tier | `off` |
| `--kv-disk-location PATH` | directory for the SSD page store; required iff `--kv-disk-capacity` is enabled | unset |
| `--kv-disk-compress off\|zstd` | zstd-1 on new GDN/hidden/cyclic writes; KV pages stay uncompressed | `off` |
| `--prefill-chunk N` | positive text-prefill chunk, in multiples of 128 | `16384` for mistral5-nano; otherwise `4096` |
| `--max-new N` | requested output-token limit | `128` |
| `--device N` | CUDA device index | `0` |
| `--kv-dtype bf16\|int8\|nvfp4\|fp8` | KV-cache storage; `fp8` is mistral5-nano's attention state, its only format, and other targets reject it | `fp8` for mistral5-nano; otherwise `nvfp4` |
| `--sage` | Sage3 recipe on NVFP4 KV: V is stored with one scale per (dim, 16-key block), and prompt prefill runs PV as FP4 P × FP4 V (with SmoothQ); decode and verify keep BF16 P·V on the same cache. Requires `--kv-dtype nvfp4`; excludes `--keep-frac` / `--xattn-tau` | off |
| `--keep-frac F` | Sparge prompt-prefill tile skipping on NVFP4 KV: per 128-query tile, keep the top fraction `F` `(0,1]` of 64-key tiles by mean-Q·mean-K score, plus forced leading-sink and local-window tiles. `1` is dense; decode, verify and ≤6-token chunks stay dense | `1` |
| `--xattn-tau F` | XAttention prompt-prefill block skipping on NVFP4 KV: keep the 128-key blocks covering attention mass `F` `(0,1]` once more than 8,192 keys are visible. `1` is dense; exclusive with `--keep-frac` below `1`; decode and verify stay dense | `1` |
| `--spec none\|dflash\|mtp` | explicit backend override; `mtp` is mistral5-nano's MTP head and other targets reject it | DFlash2 if present; MTP for mistral5-nano; otherwise off |
| `--draft-tokens N` | DFlash2: Qwen3.8-27B `1..7`, Flash-Next and Qwen4-35B-A3B `0..7` (with `--adaptive-draft`, the ceiling); MTP `0..3` (0 selects 3) | automatic: `7` for Qwen3.8-27B and Qwen4-35B-A3B, ceiling `3` for Flash-Next (`7` with `--expert-helper-pci`, capped at K5 from C3) and mistral5-nano; otherwise unset |
| `--adaptive-draft` | Qwen3.8-27B and helper Flash-Next: pick the live draft arm by `E[Y]/T(arm,C,L)` (nested hop acceptance; DFlash learns engine-global hop hazards from one exploration round in 32, and tree depth hazards from every tree round; forgetting least-squares T that discounts every arm each round at its batch size; an arm without fresh timing evidence is predicted by a line in verify tokens through the fresh arms, from the nearest batch size when its own has too few, and runs only when the model's error band cannot exclude it; a cold engine runs the smallest and largest chain arm first; a switch margin of 1 ms on Qwen3.8-27B and none on helper Flash-Next, whose arms each have their own captured graphs). Primary-only Flash-Next takes its FX1 table width within the ceiling, without exploration. DFlash with `--draft-tokens N` (N=5..7) captures chains `{3..N}` plus a `k=2` chain for batches of nine or more, `--draft-tokens 4` stays `{4}`; Qwen3.8 DFlash2 adds the `W=12` tree arm for batches of up to four. On Qwen4-35B-A3B and Mistral 5 Nano, choose one available chain width for the live batch from estimated published tokens per second; the Engine learns during generation and periodically tests other widths | on with automatic DFlash2 or MTP; otherwise off |
| `--dflash-verify-width N` | pin the draft window's DFlash verify width (`W=k+1` chain, wider: packed tree, at most 16) for every batch size and disable the adaptive tree arm; chain-only targets require `W=k+1` | auto |
| `--dflash-p-less-draft-temperature T` | Pins the DFlash2 draft temperature `0..2` for p-less requests: drafts are drawn from the 16-candidate path-select softmax at `T` and verified against that proposal, so output stays exactly the p-less target distribution. `0` drafts greedily. Unset, the engine calibrates it online per p-less `--temperature` and draft length: every chain round scores eight candidate temperatures against the verified target distribution and the next round uses the best ([calibration](performance.md#dflash2-p-less-proposal-calibration-2026-10-03)) | calibrated |
| `--lm-head-draft` | optimized proposal head | on with automatic DFlash2; otherwise off |
| `--vision` | enable image/video input and load Vision GPU allocations | off |
| `--no-cuda-graph` | disable CUDA Graph decode | graphs on |
| `--context-checkpoints off\|on\|a,b,c` | automatic prefill ladder: `off` captures none, `on` uses the standard marks (24576, 36864, 53248, 77824, 102400, 151552), and a comma list sets custom marks. `on` and custom lists require DFlash, selected automatically or with `--spec dflash`. Marks at or above `--max-context` stay unused. Advertised freeze `F` is the committed chunk end at or past the mark, not the raw named size. Turn-rollback and turn (rewrite) checkpoints do not depend on the ladder. | `off` |
| `--ngram-table PATH` | Qwen4-family identities (qwen3.8-flash-next and qwen4-35b-a3b) only, and required by them: the target's 8-bit n-gram (PLE) table file (`ngram_table.int8.bin`); other targets reject it | unset |
| `--ngram-ram-capacity off\|N` | Qwen4-family identities only: N MiB of unlocked host RAM (records plus a 60 MB index for the real table) holding a scale-ranked subset of the n-gram table's rows, chosen and copied by a scan of the whole table during startup (with `--expert-helper-pci`, concurrently with the routed-record pass); resident rows are never read from the SSD. Startup fails when N plus the host regions startup has yet to allocate and 4096 MiB of headroom exceed `MemAvailable` or the cgroup's remaining `memory.max` (its inactive file cache counted as free), or when N exceeds what the whole table needs (49,495 MiB is the largest value Flash-Next's real table accepts; larger values are rejected, not clamped). The region is not locked, so host memory pressure can swap it. On qwen4-35b-a3b a 4 GiB tier shortened prose decode rounds by 5–6% at 8–12 concurrent requests and code or single-request rounds by at most 1%. Other targets reject it | `off` |
| `--expert-ram-capacity all\|N` | mistral5-nano only: N MiB of pinned host RAM holding routed-expert records its VRAM cache does not, read through mapped memory; the records neither holds are read from the artifact on demand. `all` pins every record outside VRAM (about 23 GiB beside a 23 GiB VRAM placement). With `--expert-helper-pci` it sizes the shared pool of copies of helper-owned records instead (unset or `all`: 8192), and the experts at home in host RAM are pinned besides. Other targets reject it | `all` |
| `--expert-helper-pci DOMAIN:BUS:DEVICE.FUNCTION` | Experimental gfx1201 R9700 expert helper for decode, verification and prefill: one address for Flash-Next, up to two for mistral5-nano by repeating the flag; requires `NINFER_ENABLE_HIP_EXPERT_HELPER=ON`; no helper by default | unset |
| `--expert-helper-return serial\|concurrent[:W]` | Startup-only Nano FP32 returns for decode and verification. Explicit selection requires exactly two helpers. Concurrent mode uses one acquire/copy launch at packed widths ≥ W (1–48, default 33); below W it uses serial | `serial` (omitted) |
| `--expert-helper-dispatch serial\|paired` | Startup-only Nano decode/verification dispatch qualification. `paired` packs routes in one pass and publishes both requests from one CUDA launch. Explicit `serial` or `paired` requires mistral5-nano with exactly two helpers. Neither changes prefill | `serial` (omitted) |
| `--expert-counts PATH` | mistral5-nano with `--expert-helper-pci` only: a local file with one decode count per routed expert, and nothing about any request. The server reads it to place the experts, adds its own counts every five minutes while idle and at shutdown, and the next start uses them. Each layer keeps the weight of at most a million columns, so old use fades. A missing file starts from the compiled counts; a file that is not this model's counts file is ignored with a warning and never written | unset |
| `--expert-mirrors ram\|any` | mistral5-nano with `--expert-helper-pci` only: which helper-owned experts can also have a copy in the RTX 5090's expert cache: those that `--expert-ram-capacity` holds in host RAM, or any, read back from their owning helpers in the background. `any` pins about 27 MB more host RAM per helper and works with a small `--expert-ram-capacity` | `ram` |
| `--output-head bf16\|mxfp8-rescore` | mistral5-nano with `--spec mtp` only: the logits of speculative rounds. `mxfp8-rescore` computes them with an 8-bit copy of the output head, made at startup, and computes the best ones of every position (at most 192, and as many of the allowed tokens under a token mask) again with the BF16 head. Rounds of more than 45 columns, prompts and scoring keep the BF16 head. The copy takes 792 MiB of device memory, which would otherwise hold 249 routed experts | `bf16` |
| `--expert-counts-history PATH` | mistral5-nano with `--expert-helper-pci` only: appends the expert use of every ten minutes with decode rounds as one JSON line, from which a default placement can be made ([Expert counts history](serving.md#expert-counts-history)). Not the file of `--expert-counts` | unset |
| `--expert-residency static\|adaptive` | Flash-Next with `--expert-helper-pci` only: `adaptive` moves routed-expert records between the 5090's fixed slots, the helper's bank and pinned host RAM while serving, following decayed decode/verification lookup rates ([design](maintainer/qwen3.8-flash-next-adaptive-residency.md#17-stage-rm-runtime-movement-between-the-5090-the-r9700-and-host-ram)); `static` keeps the startup placement. Adaptive adds 8 empty host slots per codec and registers the host pool with HIP | `static` |
| `--expert-residency-half-life LOOKUPS` | adaptive only: routed-set lookups over which a record's rate decays by half; the re-move guard is a quarter of it | `33554432` |
| `--expert-residency-hysteresis RATIO` | adaptive only: an exchange needs the promoted record's rate at least `RATIO` times the demoted one's (plus 16 lookups); at least 1 | `1.25` |
| `--expert-residency-gen5-rate N` | adaptive only: 5090 <-> RAM exchanges started per settled boundary (0 stops them) | `1` |
| `--expert-residency-x4-rate N` | adaptive only: exchanges touching the helper started per settled boundary (0 stops them) | `1` |
| `--expert-residency-gate on\|off` | adaptive only: start 5090 <-> helper exchanges only while the helper's busy time exceeds the 5090's by 5% | `on` |
| `--expert-route-profile PATH` | Qwen4 family only: keep a history of cumulative decode/verify routed-set snapshots in a per-start directory beside `PATH`; Qwen4-35B-A3B records them only while this is set, with one extra launch per layer per round | unset |
| `--speculation-log PATH` | Qwen4-family DFlash2 or Mistral 5 Nano MTP: append numeric lane, batch and request statistics as JSONL to a regular file (not a symlink); see [format and collection](serving.md#flash-next-traffic-telemetry) | unset |
| `--qsa-select-budget 512\|1024\|2048` | Qwen4-family identities only: complete four-token QSA blocks each query attends to beyond its tail | `512` |
| `--expert-prefill-activation a8\|a16` | Qwen4-family identities only: activations of the routed experts in prefill. `a8` quantizes each expert input row to E4M3 with an FP32 row scale (with the Flash-Next helper, on both cards, sending the helper half the activation bytes); `a16` keeps BF16. A8 is faster with higher measured mean KL (see the Flash-Next plan). Dense prefill, decode, and verification stay A16. Other targets reject it | `a8` |
| `--capture-context-checkpoint` | pin the current resume frontier `E` on an exact-hit / decode-only request (the same one-slot turn-rollback head automatic occupy-append already writes). A fresh one-shot run has `E == 0`, so this is a no-op unless a retained lane already exists in the process. | off |
| `--no-thinking` | disable thinking in prompt rendering | thinking on |
| `--reasoning-effort low\|medium\|high\|xhigh\|max` | select an effort exposed by the loaded chat template | template default |
| `--greedy` | exact argmax decoding | off |
| `--no-p-less-sampling` | opt out of p-less and use top-p/top-k/min-p/penalties | p-less on |
| `--temperature F` | sampling temperature override | the model's registered p-less temperature with p-less (`1.0` for mistral5-nano, `1.5` for every other registered model); otherwise registered model/mode default |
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

P-less is the default process/request truncation mode, with the model's registered p-less
temperature unless overridden, chosen by the ladder benchmark
([`docs/maintainer/ladder-benchmark.md`](maintainer/ladder-benchmark.md)); it is `1.0` for
mistral5-nano and `1.5` for every other registered model. It keeps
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

With current declared tools, Engine separately withholds suspected duplicate-tool loops
using repeated reasoning, identical calls and unchanged associated results. It can rebuild
the internal context and retry at most twice, within the original output budget and resource
reservation. Rejected calls are not printed or executed; already printed reasoning/prose is
not retracted. Exhaustion is an explicit request error, not forced EOS or an engine shutdown.
For text-only thinking requests, persistent reasoning can also trigger an internal retry:
three non-overlapping occurrences of the same exact 256-token reasoning passage must
appear in the current generated attempt, and repeated passages must cover at least 4,096
distinct redundant tokens. Overlapping windows count those tokens only once. This is a
repetition-evidence threshold, not a 4,096-token reasoning limit. The occurrences need not
have a fixed separation,
so changing words elsewhere in a multi-paragraph loop does not hide the repeated passage.
Hashes locate candidates; exact token comparison confirms them. Two copies alone do not
trigger a retry. Long reasoning without that repetition is not limited. The retry keeps
the cached prompt, including historical reasoning. It closes the open think turn and
appends the notice or rejected-call feedback. Only the failed generation is omitted. A
later retry appends another notice after the same close; the earlier notice stays. A
ready checkpoint that is a prefix is trimmed and the suffix is prefilled. Original user
content and actual tool results stay in that prompt, and an explicitly labeled engine
system notice asks for concrete progress. No call or tool result is invented. Reasoning
and duplicate-tool recovery share the two-retry budget.
Raw output and media inputs do not use these internal retries. See the serving reference
for the detector's conservative scope and recovery usage fields.

`--thinking-token-budget N` sets an optional positive uint32 cap on newly committed reasoning
body tokens. Historical input and framing do not count. The cap remains cumulative across
attempts and KV suspension, and requires thinking with parsed output. At the cap, the sampler
permits the native reasoning close, which consumes total output/context space. Caller stops,
cancellation and total output/context limits retain precedence. A capped request preserves its
analysis and disables automatic clean retries; cycle escape and framing repair remain active.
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

### Experimental expert helper

`--expert-helper-pci DOMAIN:BUS:DEVICE.FUNCTION` selects a full PCI address (four hex domain
digits, two bus, two device, one function; device 00–1f and function 0–7), normalized to lowercase.
Repeat the flag once for a second `mistral5-nano` helper; list the faster-link card first if the
links differ. `qwen3.8-flash-next` accepts exactly one address when the flag is used. Duplicate,
empty, malformed or abbreviated addresses are rejected. Both targets require a build with
`NINFER_ENABLE_HIP_EXPERT_HELPER=ON`; omitting the option keeps the CUDA-only path.

Set `ROCR_VISIBLE_DEVICES` to the selected ROCm GPU UUIDs (from `rocminfo`; comma-separated for
two) and `HIP_VISIBLE_DEVICES` to `0` or `0,1`, respectively. Without the HIP override, a
`CUDA_VISIBLE_DEVICES` selecting the NVIDIA primary can hide the helpers. Nano also requires
`HSA_USE_SVM=0` and `HSA_USERPTR_FOR_PAGED_MEM=0`.

Nano places every routed expert at one fixed home: the RTX 5090, one of the helper banks, or
pinned host RAM. Each helper computes its own routes in decode, verification and prefill. The
primary caches eligible copies in the rest of its expert memory and in KV extents no request
reserves. See the [Nano placement and execution contract](maintainer/mistral5-nano-expert-helper.md#startup-placement-and-execution)
for the split and [serving](serving.md#experimental-expert-helper-startup) for failure behavior.

`--routed-prepare host|published` is a startup-only Nano option on both the CLI and server.
Omission selects `host` during qualification. Explicit `published` requires a helper backend,
no host-home experts in the finalized placement, and all enabled MTP experts at home on the
primary. Host copies of bank records are mirror sources, not a host tail. An ineligible request
fails startup; the readiness log names the selected mode and why. Published preparation removes
the per-layer host route-ID wait in decode, verification and MTP drafting; prefill is unchanged.

The periodic `expert uses` console line appends at most 512 bytes of helper statistics from
previously settled rounds, including discarded work. It combines decode and verification in packed-width classes
(1–4, 5–16, and 17–48 columns, including verification padding), splitting a class at the
cutover if needed. Each class is tagged `S` (serial) or `C` (concurrent). Each helper’s tuple reports its share of trunk
layers and, when stamped, the mean tile-zero poll time per routed layer and the sum of its poll
times averaged over stamped rounds, in microseconds. Concurrent polls can overlap and are not
additive measures of exposed time. Bank-backed mirror decisions use a separate concurrent
sample: the maximum exposed reply wait per layer, excluding CTA scheduling and payload copies.
`skew-us` is helper 1’s publish-end time minus helper 0’s,
averaged over stamped layers served by both. `--expert-mirrors ram` does not fetch CUDA stamps;
transport experiments then report just the shares and mode tags. The base counters are unchanged.

For Flash-Next, the helper owns immutable resident experts chosen from the compiled CALIB profile and computes
them in decode, verification and prefill; prefill sends it the routed-expert activations in the
`--expert-prefill-activation` form (E4M3 rows with FP32 scales by default). Idle KV extents lent to the primary's
expert cache hold host-tail experts and mirrors (copies) of helper F3 experts in one pool ranked
by value: a tail expert's live count is weighted 10 at one active request, falling to 1 at eight
or more, and a mirror's count is unweighted. Background refill places mirrors from live decode
counts and lets either class replace a less valuable one; a decode/verification route of a
mirrored expert runs on the RTX 5090 instead. KV takes the lowest extents back first, whatever
they hold, so both classes shrink as the KV pool fills. KV/cache pressure changes primary
residency, never helper ownership.
`--expert-route-profile PATH` writes statistics and is **not** a helper placement input flag.
There is no runtime profile JSON sidecar. Startup verifies byte-preserving uploads and a
cross-device nonce before readiness; missing/unsupported devices, allocation, registration or
exchange errors fail startup without CUDA-only fallback. Startup sizes the helper's expert bank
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
FP32 join and rounds the joined sum to BF16 before injection. The split changes reduction
association. Which experts run locally in decode and verification depends on the mirrors, which
earlier traffic places. Bitwise equivalence across modes is not promised, and with the helper a
repeated greedy request can produce different output after earlier requests have changed the
mirrors. Helper inference and speed qualification are pending; this flag is experimental, not a
recommendation or a qualified performance result.

## Context and memory

The registered Qwen model IDs have a native context limit of 262,144 tokens, mistral5-nano
1,048,576. The practical
allocation on one RTX 5090 depends on the selected artifact, media workload, output budget, and
KV-cache type.
NVFP4 KV is the default and recommended storage. BF16 and INT8 remain available for explicit
numerical comparisons and diagnostics. The prepared prompt must fit
`--max-context`; generation stops at the remaining context capacity when necessary.
`--kv-capacity N` controls the shared physical Main Text KV pool independently and is rounded up to
the 64-token page size. `--kv-capacity auto` loads the selected weights, measures the remaining GPU
memory, and directly chooses the largest legal page capacity for the complete enabled runtime
layout. This includes the selected speculative backend, fixed sequence state, workspace, Vision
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
`expert-cache=<own slots>+kv-lendable=<lendable pool bytes>`, the CLI as `gpu expert cache`.
Qwen4-35B-A3B has no expert cache: startup streams each of its 10,240 routed-expert records
(16.88 GiB) once into a fixed VRAM slot, after uploading its graphs and leaving the same 32 MiB of
runtime slack, and the experts read them in place, with no per-round cache work and no host copy.
Only when that budget cannot hold every record does startup leave the coldest records, by a
compiled per-record routing prior, in pinned host memory that the experts read through its
mapping (each such read crosses PCIe, so a tail slows decode); the pool keeps all of its pages.
Serve reports the split as `experts-resident=<bytes>+host-tail=<bytes>`, the CLI as
`gpu routed experts`. Its `--kv-capacity auto` reserves `--max-concurrency` × `--max-context`
tokens when they fit beside every routed record, and otherwise the largest whole-page pool that
does (at least one request's whole context; startup fails below that), after the weights, the
Program's activations, workspace and drafter, 2 MiB per CUDA Graph it captures, 32 MiB of runtime
slack and `--kv-capacity-headroom`; at 12 requests of 128K context that is about 964K tokens.
**mistral5-nano.** `mistral5-nano/mxfp4-mxfp8` holds each of its 14,848 routed-expert records
(46.2 GiB, native MXFP4, its MTP head's 512 included) once: in VRAM slots that take the device
memory left after the weights,
the KV pool, the Program's activations and workspace, a 1 GiB reserve and
`--kv-capacity-headroom`; in a pinned host pool of `--expert-ram-capacity` MiB, read through mapped
memory; or, when the pool is smaller than the remainder, only in the artifact, read on demand.
Startup places its MTP head's records in VRAM first when it drafts (every draft step routes
through them) and last when it does not. VRAM is a recency cache: a decode, verification or draft
call copies a routed host record into one of 20 spare VRAM slots
while the block's mixer runs and moves the least recently used VRAM record into the vacated host
slot; prefill reads host records in place. KV pages that no request reserves extend that cache:
the pool lends whole extents of them (26,112 tokens; five records per sparse-attention layer, 40
or, with the MTP head, 45 per extent) as copy slots that hold copies of host records, and takes an
extent back, dropping its copies, before a request maps its pages. A routed host record then fills
a free copy slot or replaces the least recently used record of either kind, so a large
`--kv-capacity` costs decode speed only while requests occupy it. Serve reports the startup split as
`experts-resident=<bytes>+host-tail=<bytes>`, the CLI as `gpu routed experts`, including the bytes
read from the artifact. Its KV pool holds the FP8 state of
its eight sparse-attention blocks (about 5.2 KiB per token, `--kv-dtype fp8`); `--kv-capacity auto`
reserves `--max-concurrency` × `--max-context` tokens, and an explicit pool must hold at least one
request's context. A prompt is processed in `--prefill-chunk`-token steps (at most and by default 16,384), the
unit between which other requests decode. The CLI fixes this size at startup. In `ninfer-serve` it
is the workspace limit; the [internal prefill control](serving.md#mistral-5-nano-prefill-control)
can change the effective dispatch size at the next step boundary. A step wider than 4,096 tokens runs layer-major over
4,096-token sub-chunks with one expert staging per MoE layer, so a wider step prefills a long
prompt faster for about 0.1 GiB more activation memory per 4,096 tokens, and holds other
requests' decode longer. It serves one to twenty-four requests with the retention,
RAM/SSD tier, window and suspension behavior described here, without CUDA Graphs
(`--no-cuda-graph` changes nothing); its MTP head is its only drafter (see speculative decoding
above). It rejects `--spec dflash`, `--lm-head-draft`, `--dflash-*`, `--context-checkpoints`,
`--vision`, `--sage`, `--keep-frac`, `--xattn-tau`, and the n-gram and Flash-Next expert options.
Flash-Next processes a prompt in 16,384-token super-chunks of `--prefill-chunk`-token sub-chunks,
layer-major so that a layer's streamed expert records serve every sub-chunk; Qwen4-35B-A3B, which
streams no records, prefills one `--prefill-chunk` sub-chunk per super-chunk. The super-chunk is
the unit between which other requests decode and a short prompt may start. A complete DFlash2 companion enables adaptive drafting automatically with a full shared
proposal head: K3 for Flash-Next on the primary alone, K7 at compact C1–C2 and K5 at C3–C12
with `--expert-helper-pci`, and K7 for Qwen4-35B-A3B. `--spec none` disables it; `--spec dflash --draft-tokens K` fixes K
in [0,7] (the drafter's block of eight bounds it), and `--adaptive-draft` turns that value into
the ceiling. Each round runs one shared arm. Primary-only Flash-Next caps the FX1 table arm at
the configured ceiling, with no exploration or online switching. With a positive ceiling, K0 is
used only when no row can draft. Qwen4-35B-A3B uses the
[chain controller](maintainer/concurrent-inference-architecture.md#adaptive-chain-width). Helper
Flash-Next uses the online picker also used by Qwen3.8-27B: it maximizes the batch's expected published tokens per second, with the
expected tokens from per-hop rejection hazards adjusted by each request's own
hazard evidence, and the seconds from each arm's device round time at the current batch size and
context length. Round-time evidence ages with every round at its batch size. An arm without
fresh evidence (never run, or not run for about 710 rounds at that batch size) is predicted from
a line in verify tokens through the fresh arms, taken from the nearest batch size when its own
has too few, and runs only while the model's tracked error cannot exclude that it is the best;
its round then replaces the prediction. Helper Flash-Next starts from FX1 timing and hazard
priors. About one round in 32 is a probe opportunity: half draw uniformly among eligible
drafting arms to calibrate global hazards independently of the incumbent; the other half probe
an eligible adjacent arm for timing and never update global hazards. Rows whose
output limit or reservation allows fewer drafts use only that many hops of the shared arm.
Verification records, chain graphs and drafter transfer panels are sized for the configured
ceiling, so a higher ceiling costs more device memory (less expert cache) and startup capture.
For the online picker, rejected and partially published walks are not acceptance observations;
the chain controller learns from every completely observed walk, a first-hop rejection
included. With the helper,
Flash-Next carries a quarter of the preceding turn's hazard evidence on a same-law append at
the committed frontier, regardless of tier. Shared checkpoints carry no evidence, even if indexed
as a tier frontier. Primary-only Flash-Next does not train hazard evidence. Each eligible row
uses the shared arm up to its available room; unverified columns save only their routed-expert
work. For table and fixed arms, a row's output clipping alone does not change the symmetric
proposal width. Live RAM suspension preserves request-local state. All graphs, features and draft context are funded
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
eviction. Explicit nonzero values require a paged-Program identity (Flash-Next, Qwen4-35B-A3B or
mistral5-nano) and `--kv-ram-capacity`.
Expiry is demand-based and counted in whole KV extents. The flex demand is the number of
admittable F3 expert records beyond the fixed F3 slots, rounded up to extents (NVFP4: 84 records
per 15,616-token extent) and bounded by the flex region; on mistral5-nano it is the routable
records outside its VRAM slots, more than any pool that fits beside its weights holds, so it is
the whole region. An expired lane is captured only while
the lendable extents (those the expert cache holds, or whose pages are all free) are fewer than
the demand plus `--kv-idle-headroom TOKENS` rounded up to extents (default 200000; `0` stops as
soon as the demand is covered). Free pages below the region or inside partly mapped extents do
not count. Otherwise expired lanes stay retained, and they become evictable again at any
boundary where the condition holds; one expiry captures at a time. An explicit
`--kv-idle-headroom` requires a paged-Program identity and an enabled idle timeout. Startup logs the demand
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

mistral5-nano follows mistral-common instead: `--json-object` enforces a JSON object or array,
`--json-schema` enforces the schema and also carries it in the prompt's `[MODEL_SETTINGS]` block,
either answer may follow one optional `[THINK]` block, and `--grammar` is rejected.

Schema assertion numbers must preserve their decimal source value when parsed. The CLI rejects
inexact values in a messages file's tool schemas and in `--json-schema` input, reporting the
schema location; exact integer literals are retained.
