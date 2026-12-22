# AGENTS.md

## Working rules

Complete the user's explicit deliverable within the applicable product contract, choosing the
technically strongest coherent solution: optimize for architectural integrity, clear ownership,
functional and numerical correctness, and maximum relevant performance with direct code, and make
every affected implementation, test, tool, and active authority consistent with the selected
design. Never optimize for a small diff, low effort, short-term simplicity, backward
compatibility, or a superseded internal path: change size, difficulty, and compatibility are not
quality criteria. When work alternatives compete, prioritize in this order: product and
external-contract constraints, the explicit deliverable, correctness of supported behavior,
architecture and ownership, performance, and only the evidence needed to support the result. The
product and architecture described here are the current contract; a task may explicitly change
it, in which case update the affected implementation, tests, and active authorities consistently.

Correctness, performance, tests, profiling, documentation, provenance, cleanup, and tooling are
means to the requested outcome, not independent objectives; do not let supporting work replace,
delay, or materially enlarge the deliverable. Generality, defensive hardening, formal
completeness, broad compatibility, and test coverage are not goals by themselves; low
maintenance cost may distinguish otherwise equivalent designs but never justifies worse
architecture or performance. Prefer explicit target-specific implementation over framework-like
abstraction: do not add generic model graphs, family base classes, plugin discovery,
string-driven execution, hidden device allocation, runtime weight repacking, or placeholders for
hypothetical models or hardware unless an explicitly changed product contract requires them.

Before substantial work, determine the requested output and the behavior or decision it must
support; no separate planning artifact is required. Work is in scope only when it directly
contributes to the requested deliverable, is necessary to preserve an applicable product,
semantic, or external contract, resolves uncertainty that could materially change the result, or
checks a realistic regression introduced by the change. An architectural redesign, cross-cutting
refactor, or replacement of an existing path is in scope when necessary to deliver the strongest
solution; do not use scope control as a reason to ship an inferior patch, and do not expand into
unrelated audits, cleanup, hardening, compatibility work, benchmark campaigns, or documentation
projects: general preferences, future scenarios, and concerns outside the declared product model
do not create requirements. Handle incidental findings proportionally: address them when they
block the requested outcome or make it materially incorrect, include them when inseparable from
a coherent implementation, otherwise leave them unchanged and mention them only when useful to
the user. For analysis, review, or design work, the requested explanation or design artifact is
the deliverable, and experiments and code inspection serve only to resolve material questions;
for implementation work, implement the selected design completely across its affected
boundaries, remove the superseded project-owned path, and validate its supported observable
behavior; for diagnosis, establish the cause and supporting evidence without turning the task
into an unrequested fix or redesign.

Select evidence from the claim or decision it supports; the availability of a tool, test suite,
artifact, or profiler does not make its use necessary. Prefer representative evidence over
exhaustive evidence, and do not repeat an experiment unless the previous result is invalid or
inconclusive, or the new result could change a live decision. Verification must match the
semantic contract: exact comparison for exact formats and transformations, numerical or
behavioral criteria for floating-point and probabilistic work; do not substitute final-output
plausibility for verification of an operator or state transition. Record only the provenance
needed to interpret a material result: target, hardware/toolchain, workload or command, and
summarized outcome. Fixed hashes, clean worktrees, full command transcripts, raw profiler
inventories, byte-identical regeneration, and exact probabilistic outputs are not validity
requirements unless a concrete contract or the user requires them; this rule also governs
measurement reports in performance work.

Stop when the requested deliverable exists, applicable contracts are satisfied, material claims
have sufficient evidence, relevant checks pass or their limitations are stated clearly, and no
known in-scope issue prevents the result from being used; do not continue merely to eliminate
uncertainty, collect more metrics, complete a process loop, or investigate unrelated
observations. The final result leads with the deliverable, key decisions, relevant verification,
and material limitations; raw logs, experiment diaries, and intermediate artifacts are excluded
unless requested or themselves the deliverable.

When the user points out an error in the agent's execution or reasoning, never open with a
reflexive agreement such as "You're right...", "Indeed", "Exactly", or "Good question"; state
the specific mistake directly, explain its concrete effect when relevant, and say what has been
or will be changed, proportionately and without performative apology or praise.

## Current product contract

NInfer is a from-scratch C++/CUDA inference engine for maximum inference performance on one
NVIDIA primary GPU, compiled for `sm_120a` and tuned on an NVIDIA GeForce RTX 5090. Flash-Next
may use one optional startup-selected gfx1201 expert-compute helper, and DeepSeek-V4.1-Flash
may use up to two, as described below; this is not a general ROCm port or multi-GPU Engine. Three identities are
supported. The
recommended one is `qwen3.8-27b/nvfp4`; its recommended artifact is the DFlash2 variant (NVFP4
matrices, BF16 selector codebook) over the base Ostfralla NVFP4 shell. CLI/server default to
automatic KV capacity and enable adaptive DFlash2 K7 with the optimized proposal head when that
companion is present; base artifacts run without speculation. MTP execution is disabled; stored
MTP tensors remain artifact-validation inputs only. NVFP4 KV is the recommended cache format. The
second is `qwen3.8-flash-next/f3-fp8-nvfp4`, text only: its routed experts live in pinned host
memory behind a VRAM expert cache, and it requires its external 8-bit n-gram table
(`--ngram-table`), of which opt-in `--ngram-ram-capacity` keeps a startup-loaded, scale-ranked
subset of rows in unlocked host RAM (default off); its KV pool is the shared NVFP4 (or BF16) QSA state, sized by `--kv-capacity`
(`auto` reserves `max_concurrency × max_context`), with the expert cache taking the device memory
left plus whole extents of pool pages no request reserves, which the pool takes back before mapping
them. It serves one to twelve requests under the same Engine scheduling, interrupts prefill only
at 16,384-token super-chunk boundaries, and retains idle lanes for exact-prefix reuse at the current
frontier or a complete saved rewrite/occupy checkpoint. With RAM enabled, Flash-Next evicts idle
retention to complete-state RAM (or straight to the SSD tier when the complete state exceeds what
RAM can hold) after `--kv-idle-timeout` seconds (default 30; 0 disables), exempting
the most recently idle lane, and only while the KV extents the expert cache can hold (lendable)
are fewer than its flex demand (admittable F3 records beyond the fixed F3 slots, in whole
extents) plus `--kv-idle-headroom` tokens (default 200000, rounded up to extents); disposable
idle state is released without persistence. Ordinary
expiry retains its source through asynchronous complete-state D2H and releases it only at a later
completed-copy boundary. Failed RAM captures keep the lane and retry after a full timeout without
changing idle recency. Lowest-free page allocation leaves whole top extents lendable, and returned
flex slots refill from live cache frequencies, one unpublished copy at a time, only with zero local
demand misses in the latest decode/verification round and no active prefill.
Retention includes QSA pages, exact GDN and PLE state, raw n-gram history and committed tokens;
disposable turns fork independent state and
preserve their source. Shared RAM and inclusive SSD tiers transport its complete GDN/PLE/logit
continuation and QSA pages; a retained continuation larger than the RAM tier can hold is written
directly from VRAM to SSD before its lane is released, and SSD restores never need RAM; RAM-on execution uses funded output windows and secured live suspension.
Its optional DFlash2 companion enables chain-only K0–7 speculation with the full shared proposal
head: the default adaptive ceiling and per-batch table use the measured arms of the running
placement (K0–3 on the primary alone, up to K5 with the expert helper), and other arms run as
explicit fixed arms. Complete retained, RAM and SSD continuations include its cyclic draft context,
pending features and calibration; live suspension also preserves request statistics. It rejects
context checkpoints, the optimized proposal head, explicit verify widths, Vision, INT8 KV and
sparse or Sage attention. Its experimental `--expert-helper-pci` option selects one gfx1201 R9700
in an opt-in HIP-enabled build for expert ownership in decode, verification and prefill, static or
adaptive. The NVIDIA primary retains routing, shared experts, drafting and all request/KV state. In
helper mode each routed record has exactly one durable copy, in a primary fixed slot, a helper bank
slot or a startup-pinned host pool; with `--expert-residency adaptive`, same-codec exchanges
between these locations at settled boundaries follow volume-decayed decode/verification lookup
counts, and `static` (the default) keeps the startup placement. F3 tail records and mirrors of
helper-owned F3 records share its flex slots by value: a tail record's live count is weighted 10 at
one active request, falling linearly to 1 at eight or more, a mirror's is not, mirrors enter refill
on their second counted lookup, and either class can replace a less valuable incumbent past a
one-unit deadband. Demand keeps GCLOCK and never evicts a mirror the current layer routes. KV
reclaims whole low extents first, regardless of class; mirrors use cache-held slots but do not
count toward idle-KV eviction demand. A decode/verification route whose record is resident only on
the primary runs there; a mirrored route runs on the side that a startup-fixed per-shape-class
table selects (the primary by default and always in the Engine); a mirror copies the helper's
durable copy. The helper returns its FP32 partial rounded to BF16; the primary adds it to the
unrounded local partial in FP32 and rounds the result to BF16. Mirrors and adaptive residency
follow earlier traffic, so helper greedy output can depend on prior requests. Prefill splits by the
residency at its round's start and streams no windows: each prefill sub-chunk of at most 4,096
tokens sends its helper-owned routes to the R9700 through a two-entry DMA ring (BF16 return),
overlapped with the primary's work on the next sub-chunk, while the tail is read from mapped host
memory. Startup streams each record once into the fixed slots, helper bank or mapped tail, copying
selected helper records to warm mirrors in the same pass. The host pool pins the tail, plus a fixed
slack registered with HIP when residency is adaptive; mirror refills from the helper bank use one
pinned record of staging.
Helper completion joins settled rounds; failures poison execution without fallback.
Compiled routing counts are placement policy, not artifact metadata or continuation state; they
set the initial placement and the adaptive policy's prior.
Helper-enabled inference/performance qualification remains pending; default execution is unchanged.
The third is `deepseek-v4.1-flash/gsq-rco-coder`, text only, in development: DeepSeek-V4.1-Flash
as ISTA-DASLab's GSQ-RCO Coder GGUF quantized and pruned it (192 of 384 routed experts per layer),
ingested losslessly, with GGUF IQ1_M, IQ2_XXS and IQ2_XS routed experts and Q5_K, Q8_0, BF16 and
FP32 dense tensors, run with int8 activations quantized per 32. The experimental 1214 artifacts
use the same execution identity and codecs with native 1214 weights. The dry build uses the 1017
keep list and flat importance; the calibrated build uses an explicit 1214 keep list and matching
importance statistics. A 1214 superset can store the calibrated cal1 core, the audited +1.5 GB
code extras and a data-selected decomp inventory. `--expert-profile cal1|code|decomp` selects one
at startup, defaulting to `code` if present or `cal1` on a decomp-only superset. Both expanded
profiles require two static helpers, no flex mirrors and no host tail. Code admits extras on
Hot before its mirrors. Decomp places the IQ core and extras jointly across the three cards and
reserves the artifact's minimum Hot mirror headroom at the requested KV capacity. Marked decomp
binds a codec pair per active record. It charges exact encoded bytes and fixed projection
launches for ownership and mirrors, and selects a homogeneous or projection-bucket schedule
per device, layer and phase. Each mixed schedule merges once in original route order. Legacy
profiles keep their execution and continuation identities; marked decomp is GPU-unqualified.
A typed record may combine any two codecs, and a helper may own or copy it when the gfx1201 Op reads
both. By default the 5090 owns every optional per-record source MXFP4 replacement of an
unmarked pack, which is never mirrored; a marked pack places all of its records by cost. The primary
reserves the exact bytes of its pinned records before placing the others. `--expert-primary-pins` changes which decomp records it must own. Code uses true widths 193–201 in a 224-row router bucket; decomp also
uses that bucket where it fits and the 320-row bucket otherwise. Cal1 keeps its 192 packed rows. SSD namespaces
distinguish profiles by selected numerical content. The expanded profiles await GPU qualification. The artifact's exact output-norm identity selects the
checkpoint's frontend profile and expected Engram source SHA-256; the DSpark appender also
requires the base and drafter checkpoints to match. Each uses its checkpoint's external IQ4_NL
Engram table (`--ngram-table`), of which `--ngram-ram-capacity` (default 4 GiB) keeps the highest-
ranked rows in unlocked host RAM. Each routed record has exactly one durable copy, in a primary
slot, a bank of its optional `--expert-helper-pci` gfx1201 helpers (HIP-enabled build) or a
startup-pinned host tail. Startup placement balances the participating GPUs' modelled busy times
from compiled routing counts. The 1017 prior uses recency-weighted served decode/verification
lookups. Canonical 1214 cal1 uses the production assistant-generated prior; code uses its
teacher-forced pruned prior; decomp joins audited full-model teacher-forced counts to its
active source IDs. Unmatched native 1214 keeps use uniform counts. The counts are placement policy, not artifact metadata or
continuation state. Static pair residency packs both helper
banks' remaining budget with copies of records owned by another GPU, ordered by expected service
relieved at the durable owner per encoded byte and skipping records that do not fit. `--expert-pair-split
layer-balanced` (default `ranked`, qualification pending) keeps the primary's records and divides
each layer's other records between the helpers by expected busy time. Startup leaves 512 MiB of each helper's
record budget unallocated; `--expert-helper-margin MIB` lowers that to at least 64 MiB on two static
helpers (qualification pending). Each decode/verify layer starts from its
durable assignment and picks the directed prefix of eligible active copies that most reduces the
modelled maximum busy time, or keeps the durable assignment. The model prices distinct record
reads, compact packet columns and first-packet service with each side's link costs. Prefill
never uses copies. Residency is static by default; `--expert-residency adaptive` in the HIP-enabled zero- and
one-helper layouts exchanges same-class records between pinned RAM and either GPU's fixed slots
at settled boundaries, following volume-decayed counts of distinct routed records per
decode/verification forward. The intended deployment uses the 5090 and two R9700s. Its
unqualified no-tail adaptive candidate exchanges same-class records between the three cards via
pinned staging and refills peer mirrors using live traffic counts. Adaptive placement and its
volume-decayed policy share the checkpoint-selected prior; adaptive helper mirrors remain peer-only.
Two-helper execution
starts only on independent paths of at least Gen4 x8 primary and hot and Gen4 x4 cold capacity and is not
yet hardware-qualified (plans/deepseek-v4.1-flash.md Section 8.4). The experimental opt-in
`--expert-flex-mirrors` lends wholly unreserved KV extents to primary copies of helper records
with static helper residency or the adaptive pair candidate. KV admission retires those copies
before mapping the pages. A retained lane keeps its frontier pages mapped; closing or trimming a
lane lends only whole free extents after their last KV accesses. Prefill uses only durable records. With helpers, different batch shapes or earlier traffic can change which records contribute
to a BF16 partial, so greedy output need not repeat. Decode
and verification exchange each layer's helper routes through the decode mailbox; prefill sends
every sub-chunk through the DMA ring. The primary retains everything else and all request
state. Each helper returns its FP32 partial rounded to BF16. On the pair, DMA prefill adds Hot
to the local routed sum before Shared and Cold after Shared; decode and verification add Hot then
Cold to the local routed sum before Shared. A single helper's partial joins after Shared. The
primary performs these additions in FP32. Each addition also checks the partial's values: a
non-finite one, or a magnitude above 2^30, poisons execution at the end of that round like any other
helper failure, before anything is published. Finite wrong values pass; VQ4B6 and VQ4B7 records
cannot produce others. The requests in progress end with `expert_helper_fault`,
and shutdown then saves no state held only in VRAM or RAM. With static residency an idle Engine
also rechecks the helpers' resident records against their upload checksums, one part of one record
per card every 250 ms; a mismatch that a second read from memory confirms poisons execution in the
same way, and so does a card's third unconfirmed one. Request state has
model-defined formats in per-lane slots and a paged pool sized by `--kv-capacity` (at most
3,000,000 shared tokens; `auto` reserves `max_concurrency × ceil(max_context / 64)` pages and
rejects totals above 46,875 pages); `--kv-dtype` accepts only its default `nvfp4`, which selects
nothing for it. Prefill runs the full forward in
sub-chunks of at most 4,096 tokens, interrupted only at prefill step boundaries (super-chunks
of `--prefill-step` tokens, 16,384 by default, and the system-prefix frontier with system-prompt entries). `--prefill-mode replay`
selects DeepSeek's trained-for 8B-active prefill: decoder SWA bounded replay runs layers 20–39 only
on the last 128 tokens of each prompt append, with their windows truncated there. The system-prefix
frontier ends one append, and an append shorter than 128 to a held lane runs the full forward.
Decode remains 16B-active. Replay stays opt-in pending S33 state, performance and task-quality
qualification; it is then a candidate default only with the user's approval. Replay supports zero
or two expert helpers; one helper is unsupported. On the pair,
each encoder sub-chunk and the decoder tail use independent, durable-only prefill DMA rounds.
Retention, turn checkpoints and the tiers hold the replayed state. It
serves one to sixteen requests under the same Engine scheduling and reserves output KV to
completion. A request that allows prefix reuse leaves its lane retained at the exact state of the
tokens it appended (sliding-window rings, compressor pending pairs, its compressed-KV pages,
Engram history, DSpark rings and frontier hazard evidence, committed tokens) for exact-prefix reuse at that
frontier, or at a turn checkpoint (a slot and DSpark-ring snapshot at the end of its last
prompt's last message, or before a token prompt's last token; the append-only pool needs no page copy); disposable turns fork it into
another lane and take no turn checkpoint of their own, and admission releases retained lanes,
disposable first, then least recently used.
Its opt-in RAM tier (`--kv-ram-capacity`, recommended 8 GiB, at most 16 GiB) stores a cache-writing
lane before admission releases it, in the shared tiers of `src/runtime/kv_tiers` with a token-only
identity: its pages, its tokens and opaque continuation images (slot, DSpark rings, Engram history
and any frontier hazard evidence) of its frontier and turn checkpoint; a later prompt extending either restores it
into an empty lane bitwise. The SSD tier behind it (`--kv-disk-*`) is keyed by the artifact's
tensor content, the page geometry, the continuation layout, the prefill mode and the Engram tier's
content identity,
written behind while idle or when RAM needs room and completed at shutdown. With
`--kv-ram-system-prompts N` it keeps up to N RAM-only system-prompt entries: a chat's prefill
splits at its system prefix (BOS through the system turn, tools and response format, before the
first user token), and a missing prefix is stored there (pages and one image, no page copy), so a
later conversation of that system turn restores it exactly. A cancelled prefill
that continued a retained lane or tier entry returns the lane to retention at the state it resumed,
which the continuation made its turn checkpoint. Generation recovery (cycle exit and the
repeated-reasoning, duplicate-tool and reasoning-limit retries) runs in the native format: the
failed turn closes empty or with the rejected DSML batch, feedback follows as `<tool_result>` or
system turns, and a retry resumed at its lane's turn checkpoint keeps it. The first polling nudge
keeps historical reasoning; reasoning-backed retries and terminal escalation omit the selected
proof's historical reasoning and reuse only complete matching continuations. If the edit
invalidates the turn checkpoint, the retry can run on a disposable lane beside the retained source
or after saving it to RAM. If neither fits, the retry may replace the source and its next turn can
reuse only the other matching continuations still available. Chunked execution stays
off; it has no idle eviction, suspension or context-checkpoint ladder. Its DSpark
companion supports fixed K1–5 or online adaptive K0–5 at all batch sizes. `--adaptive-draft`
uses the December 14 1017 pair sweep as shared startup priors for both checkpoints, then selects
one batch arm by predicted published tokens per second with each row's own funded extent. The shared picker learns
law-specific pooled DSpark hop hazards only from uniform drafting probes, with no width factor;
request evidence only predicts. Live rounds fit settled Program time by compact batch size and
context length, excluding graph capture or reinstantiation, KV-copy overlap (including SSD
restore scatters), and clamped rounds. Offline timings are fallbacks, not regression samples.
Context adjustment requires enough live samples and within-arm length spread to fit a shared
slope and stays within each arm's observed range. Clamped or partially published walks do not
train hazard evidence. Draft-temperature calibration
resets for each request. Same-law exact-frontier appends inherit one quarter of the hop-hazard
evidence, including through RAM/SSD. Turn and system checkpoints carry no hazard evidence.
The 1214 pair's adaptive performance requires GPU qualification with the native companion.
DSpark reports published tokens' log probabilities from their live verify columns. The router
skips padding routes only without helpers.
Early answer-loop detection runs only for requests that open with thinking off, with an active tool
grammar and before any tool call; thinking and tool-free requests retain only the exact long-span
detector and its existing behavior. An early hit can force the native DSML opener once per request,
preserving published text within the attempt's remaining output budget; a malformed forced call or
a recurring loop exhausts recovery.
Short exact loops are cut in either mode without using a replacement attempt: a reasoning unit of at
most eight tokens repeated for 128 tokens resumes before its second copy with one exclusion, or
closes the reasoning after three such cuts; an argument unit of at most four tokens repeated for 512
tokens redraws its unpublished tool block once, after which repeated data stands.
A request that opens with thinking off and can call a tool hides its first content close before any
call and withholds later text: a valid call releases it, and any other ending, a second close or 256
text tokens without a tool block drops it and ends the turn as at that close.
`--speculation-log` (DSpark) and `--expert-route-profile` write the Flash-Next formats. JSON-schema, `json_object` and grammar output constraints and declared tool schemas
constrain decoding with masks built during the forward. DSML string arguments use the native raw
form; embedded JSON escapes the fullwidth DSML bar. A deferred, decoded argument assertion can
use bounded clean recovery without reusing unmatched state or publishing the invalid block.
Framing mismatches fail without retry; truncation withholds markup from the reserved trigger. It rejects Vision, DFlash2, MTP and sparse or Sage attention.
The workload is one NVIDIA primary, at most the target's startup-selected helpers, one resident
model instance, and a startup-fixed one to twelve active requests on Qwen or one to sixteen on
DeepSeek.
The Engine forms one compact decode batch per round boundary with bounded FIFO
ingress. A short text prefill may interrupt a large prefill at a completed chunk boundary only on a genuinely
available spare lane with its own feasible resources; the suspended owner retains its lane
and state and must advance another chunk before another interruption. With RAM caching enabled, output KV is reserved in windows of at most 8192 tokens. Settled
active continuations may suspend to secured RAM under actual KV pressure and resume on a free lane;
request output limits and logical identities remain unchanged. RAM-off uses completion reservation.
General preemptive continuous batching, priority/QoS scheduling, additional
checkpoint targets, and retargeting to another execution platform are outside the current
product. Optional reasoning-token budgets count newly committed reasoning body IDs in the current attempt and survive KV suspension.
Every replacement refunds discarded reasoning against both allowances, even if it streamed,
and unpublished answer and tool tokens against the output allowance, not against standard
completion usage. Streamed answer text and scores or tool calls stay charged. Reasoning streams
eagerly regardless of `preserve_thinking`. Completion reservations
are re-funded at the refunded size without clipping for KV or context. At the cap, any cycle
evidence in the current attempt prefers a funded ordinary
repeated-reasoning retry; otherwise sampling forces the native close. Total output/context limits
and caller stops retain precedence. After a forced close, published analysis stays visible and
ordinary clean retries stop. A selected tool-cycle intervention first nudges with tools enabled
and no new reasoning; an intervenable repeat after that nudge gets the terminal tool-free attempt.
Affirmed polls still publish. Cycle escape and framing repair remain active. Twenty reasoning-cycle
exclusions in committed rounds of one attempt are sufficient for a repeated-reasoning retry below the
cap when the frontend provides a text-only recovery context. On text-only parsed chats, two unchanged tool cycles with repeated reasoning or three
unchanged tool cycles without it can prove a period of one to four rounds. At three to five cycles
of reasoning-free proof, recovery nudges once if an ordinary retry remains; an affirmed poll
publishes and disarms the proof for the request. Matching proofs are evaluated independently, and
terminal escalation takes precedence over weaker proofs. Without a forced close, a matching
six-cycle proof or an unnudged matching proof after both ordinary retries takes the terminal
attempt directly. That one final attempt admits text but no tool block. It uses the same refund rule
and returns a normal answer on completion, or an exhausted error if recovery fails. Per-request `cache_write: false` supports disposable turns that fork coherent cached
state into independent allocations, preserve the original through initialization, suppress reuse
checkpoint captures and RAM/disk writes for the branch, and prioritize disposable idle state for
eviction. An ordinary original may migrate to full-state RAM storage to free a lane; this is not
branch persistence. This is a trusted local, single-owner project, and requirements from a different
workload, trust model, or deployment model are out of scope until the contract is explicitly
changed.

## Sources of truth

Read only the current authorities relevant to a live decision in the task; this list is a
routing map, not a mandatory reading list:

- `README.md` and executable `--help`: delivered capabilities and exact commands;
- `docs/README.md`: documentation map; `docs/cli.md`: CLI input, sampling, speculative decoding, and runtime
  options; `docs/serving.md`: OpenAI/Anthropic HTTP behavior; `docs/performance.md`:
  performance methodology and results;
- `docs/maintainer/concurrent-inference-architecture.md`: request/slot lifecycle, scheduling,
  batched execution, CUDA Graph, and speculative-concurrency semantics;
- `docs/maintainer/paged-kv-cache.md`: KV capacity, page ownership and retention, physical
  layouts, and paged consumer contracts;
- `docs/maintainer/artifact-container.md`, `storage-layouts.md`, and `tensor-formats.md`:
  generic `.ninfer` contracts;
- `docs/maintainer/qwen3.8-27b-artifact.md`: the registered target's inventory, storage profiles,
  conversion, and binding;
- `docs/maintainer/qwen3.6-27b-model.md` (also: family/Variant package structure): Qwen3.6-family
  27B model mathematics, dimensions, and state semantics;
- `docs/maintainer/qwen3.8-flash-next-artifact.md` and `qwen3.8-flash-next-plan.md`: the
  Flash-Next artifact, model facts, Program design, measurements, and Engine integration;
- `docs/maintainer/op-development.md`: Op admission, contracts, ownership, qualification, and
  performance-evidence rules;
- `docs/maintainer/kernel-iteration.md`: Layer 0-3 CUDA speed procedure (`tools.kdev`
  bound/mma/Op sweep/production path);
- `docs/maintainer/ladder-benchmark.md` and `eval/README.md`: the sampler and model quality
  benchmark (task families, placement, statistics, temperature recommendation) and the
  evaluation commands;
- `docs/maintainer/merging-to-master.md`: the gates every merge into `master` must pass, their
  commands, and how the result is recorded;
- `docs/maintainer/code-quality.md`: compiler-warning, clang-tidy, formatter, linter, spelling,
  and sanitizer gates, their pinned versions, commands, and suppression policy;
- `docs/maintainer/upstream-sync.md`: porting from upstream Neroued/ninfer `dev` (remote
  `upstream`): the last reviewed upstream commit and per-commit verdicts, so a new review starts
  after that watermark and updates it;
- `include/ninfer/engine.h` and `include/ninfer/types.h`: in-tree C++ product interface.

## Product and ownership boundaries

These boundaries govern ordinary implementation work; an explicit architecture task may revise
them, updating the corresponding authorities and implementation together.

| Module | Owns | Must not own |
|---|---|---|
| `.ninfer` | the only C++ product artifact | `.qus` fallback, extension detection, compatibility shims, a second product lane |
| `include/ninfer/engine.h`, `include/ninfer/types.h` | the opaque Engine interface used by in-tree applications and owning host values; NInfer does not install or export a C++ SDK | |
| `include/ninfer/ops/` | repository-internal semantic Op contracts | |
| `src/core` | device primitives, tensors/views, checked layouts, arenas, graph RAII, physical KV-cache containers, raw transfer mechanisms, optional HIP resource RAII and runtime-neutral mapped-mailbox transport, the paged external row store (O_DIRECT whole-page reads, I/O pool, set-associative row cache and RAM tier, with no row codec) | expert placement, model mathematics, row codecs or row addressing |
| `src/artifact` | generic `.ninfer` framing, descriptors, binding primitives, materialization | checkpoint execution semantics |
| `src/ops` | every semantically closed Op implementation, including fused, fixed-shape, and device-specialized paths; ownership follows the mathematical or state-transition contract, not the first model caller or demonstrated cross-target reuse | |
| `src/targets/qwen3_6` | shared Qwen3.6-family architecture code used by the Qwen3.8-27B target (Qwen3.8-Flash-Next uses only its frontend and output semantics): tokenizer/template and output semantics, media preprocessing and MRoPE prompt construction, owning prepared-prompt/output-session types, semantic weight-view schemas, passive Vision definitions, and the fixed planning/Program/Text/Vision/speculative/state/workspace/CUDA-Graph algorithms | target identity, registry entry, artifact binder, target leaf implementation, storage for a live Program instance |
| `src/targets/<package>` | registered checkpoint identities, storage profiles, binder, `LoadedModel`, configuration, populated family model-view values and private leaf payloads, diagnostics, graph frontier values, and exactly three execution-leaf families (attention projection, GDN projection/control, post-mixer); aliases and instantiates the family runtime types | a copied Program, Text/Vision/speculative schedule, workspace composition, state transaction, or graph-capture algorithm; leaf Ops remain in `src/ops` |
| `src/targets/qwen3_8_flash_next` | the Flash-Next identity, binder and `LoadedModel`, its own Program (Forward, State, its expert placement inputs, warm flex ranking, refill weight and KV-extent lending over `src/runtime/expert_offload`, its n-gram row codec, hash and resident-tier policy over the core row store, and the PLE row feeder; the Qwen3.6 family runtime does not apply to its hyper-connected MoE layers), and `EngineProgram`, the adapter that maps the ConcurrentExecutor's Program surface onto that Program; it reuses the shared Qwen3.6 frontend | family Program types, the Engine scheduler, KV-tier or speculative machinery it does not run; Ops remain in `src/ops` |
| `src/runtime` | common contracts, generated-token transaction/publication policy, public Engine PIMPL, the ConcurrentExecutor's frontend, prepared-prompt and output-session types taken from the target instance (a closed variant over the concrete frontends in the Engine), and target-neutral token grammars (`src/runtime/grammar`) | model mathematics, target state, or a virtual frontend interface |
| `src/runtime/kv_tiers` | the target-neutral host KV tiers: the pinned RAM tier and the SSD tier (entry container, index, LRU, pinned arena, spill worker, file format and fingerprint), their reuse readiness rule, and transport of core state containers and of opaque target continuation images keyed by a target identity codec and target-state descriptor | a target's identity semantics, prefix hash, continuation layout or reuse decision |
| `src/runtime/expert_offload` | the target-neutral expert-offload runtime over the MoE and IQ record codecs and the mapped mailbox: the helper set and its lifecycle (one or two helpers), round submission and join, bank, slot and side directories, primary residency with mirrors and flex refill, adaptive residency movement and its policy, round timing and route profiles, parameterized by a target's model view, compiled routing counts, warm flex assignments and per-round refill weight | model mathematics, record codecs, routing formulas, a scheduler of its own, or a target's record value, flex ranking and KV-extent lending |
| `src/runtime/generation/adaptive_draft.h` | the shared online arm picker, timing regression, exploration, and pooled and request-local hazard estimation | target-specific priors, draft/verify execution, or continuation storage |
| `src/runtime/speculation` | the measured per-batch width policy and request-local step-down used by Flash-Next, the p-less proposal calibrations (Engine-wide prefix acceptance per target temperature and draft length; request-local mean overlap), and the chain-commit host rules (round statistics, partial-commit trim, sampling-count rollback, mask-withheld calibration) | a target's measured tables, drafter mathematics or target state |
| `src/media/decode` | consuming already-owned bytes | URL/path/data acquisition, which belongs to `src/product/media_acquire`, CLI, or serving and is not linked into a target |
| `src/product/prompt_input` | the shared product-side JSON/message-to-owning-input adapter | |
| `src/serve` | protocol translation and transport | |
| `tools/convert/<target>`, `tools/reference/<target>`, `tools/parity/<target>` | target-private conversion, correctness, and diagnostic implementations | |

CLI, server, and benchmark call only the public Engine for inference.

## Compatibility and document lifecycle

Project-owned C++ APIs, CLIs, Python tools, fixtures, reports, formats, and active documentation
do not preserve backward compatibility: when a task replaces project-owned behavior, remove the
obsolete aliases, fallbacks, transition branches, and tests in the affected contract instead of
maintaining two paths, without turning that into unrelated repository-wide cleanup. The
advertised OpenAI and Anthropic protocol surfaces are real external contracts; a change to
their behavior must update the affected schema tests and serving documentation together.
Integrate stable requirements into the existing active reference; use a temporary dated plan
only when active work genuinely needs one, remove completed or abandoned plans, and do not
create parallel `final`, `v2`, or `new-design` references.

## Numerical correctness

When a task changes numerical behavior or makes a numerical claim, identify the mathematical
oracle, represented public inputs, explicit semantic cast/quantization/state boundaries, output
criterion, and real model shapes relevant to that claim. If a route's private precision or
reduction profile matters to the evidence, describe it as an implementation profile rather than a
semantic requirement. Apply exact, tolerance-based, or behavioral comparison according to the
actual semantic contract.

Every floating-point Op has one independent naive FP32/FP64 mathematical oracle; exact transforms
and codecs have one independent exact oracle. The oracle evaluates the complete logical formula
from the represented public inputs and, for packed weights, decodes the signed code with the exact
stored scale. It does not copy a production kernel's staging casts, reduction tree, workspace dtype,
or another implementation's output.

The oracle does not prescribe a production arithmetic path. Unless an intermediate value is an
observable Op output, explicit Cast/quantize/dequantize result, registered codec value, or specified
persistent state, kernels may choose the natural intermediate precision, instruction operands,
reduction association, workspace representation, and kernel decomposition for their route; a
fused kernel need not reproduce an unfused BF16 materialization and may use a lower-precision
intermediate when that is the natural qualified implementation. Every production route is checked
directly against the same oracle with a criterion appropriate to its output and implementation
profile; pairwise implementation parity is supplementary evidence only.

Where relevant to the changed behavior, account for numeric-format decode, BF16 fusion order, FP32
GDN state, BF16/INT8/NVFP4 KV, MTP accept/commit state, arena lifetime, and CUDA Graph address
stability. This is a risk map, not a checklist for every numerical task.

## Code and comment quality

The quality bar is code a demanding senior reviewer would merge without comment, on the first
submission. Every change is correct at its boundaries, explicit about ownership and invariants,
consistent with the code around it, and free of anything it does not need. A change that works
but is unclear, loosely typed, under-checked, or inaccurately commented is not finished; shipping
sooner is never a reason to lower this bar.

Code:

- Encode invariants in types where C++ allows it: distinct enums or strong types rather than
  interchangeable `bool`/`int` parameters, `[[nodiscard]]` on results that must be consumed,
  `const`/`constexpr` by default, and RAII ownership for every resource (device memory, streams,
  events, graphs, files, threads, sockets).
- Check every fallible operation (CUDA runtime/driver calls, kernel launches, I/O, parsing,
  allocation) where it fails, and propagate a typed error with context; never discard a status,
  swallow an exception, or log-and-continue past a broken invariant.
- Size, offset, and index arithmetic cannot overflow at real model shapes. Host code uses 64-bit
  element and byte offsets for tensors, arenas, and workspaces, with explicit and justified
  narrowing and no product of two 32-bit values widened after the fact. Device code may index in
  32 bits, which saves registers and instructions, only when the kernel's documented shape
  contract bounds every product below 2^31 and its host launcher validates that bound.
- No undefined behavior, data races, or unstated synchronization assumptions. A kernel's
  correctness under concurrency is demonstrated with compute-sanitizer, not inferred.
- No dead code, commented-out code, unused parameters or variables, debug output, duplicated
  logic, or hooks for hypothetical callers. Names state meaning and unit (`bytes`, `elems`,
  `tokens`, `rows`) where a bare number would be ambiguous.

Comments:

- Comments state what the code cannot: why this approach, the invariants and preconditions it
  relies on, units, layouts, alignment, numerical reasoning, hardware limits, and
  synchronization. A comment that restates the code is removed.
- Every kernel documents its grid/block/warp-to-data mapping, shared-memory layout,
  synchronization points, and the shapes and alignment it requires. Every Op and every
  non-obvious interface documents preconditions, ownership and lifetime, and error behavior.
- Comments are part of the change: code that changes without its comments is a defect, and a
  stale or inaccurate comment is fixed or deleted when found.
- Comments describe the current code, never its history or the process that produced it ("now",
  "new", "fixed", "previously", "as requested", task or agent references); history belongs in
  commit messages and the active references. No `TODO` without the concrete condition that
  resolves it.
- Comments and documentation are precise English in complete sentences, with correct spelling
  and consistent terminology.

The gates are enforced in two tiers; no hosted CI runs them.

- **Every commit, on any branch.** The commit hook (`.githooks/pre-commit`, enabled by
  `./scripts/dev-setup.sh` or `git config core.hooksPath .githooks`) formats and lints the staged
  files, folds the automatic fixes into the commit, and fails only when a check still fails.
  Every build is `-Werror`. While working, run the fast unit tests often
  (`./scripts/run-unit-tests.sh --fast`) and `./scripts/run-clang-tidy.py --changed` on C++ or
  CUDA changes.
- **Every merge into `master`.** Every formatter, linter, compiler warning, clang-tidy check,
  unit test, Engine test, compute-sanitizer tool, and AddressSanitizer run passes on the commit
  being merged, as [`docs/maintainer/merging-to-master.md`](docs/maintainer/merging-to-master.md)
  specifies.

[`docs/maintainer/code-quality.md`](docs/maintainer/code-quality.md) describes each gate. The
tree is clean under every gate, so any finding belongs to the change that produced it and is
fixed; a suppression is reserved for correct code, is scoped to one line, and states its reason.
Never weaken, disable, or bypass a gate (`--no-verify`, removing a check or flag) to land a
change.

## Performance work

CLI, serve, Engine A/Bs, and decode-speed work use the Engine default `--kv-dtype nvfp4` unless
the task is numerical identity, a long-context capacity comparison, or an explicit dtype A/B.
Pass `--kv-dtype bf16` when uncompressed KV is the contract.

Kernel speed work follows [`docs/maintainer/kernel-iteration.md`](docs/maintainer/kernel-iteration.md),
including the `tools.kdev` recipe/bound/mma procedure; do not implement an idea the classifier
refuses.

Define a performance claim at the level where it matters (operator, schedule, request phase, or
end-to-end inference) and measure that level directly; use whole-inference profiling when
end-to-end attribution remains unresolved, and kernel profiling only once a specific kernel is
identified.

## Tests and verification

Add or retain a test only when it protects supported observable behavior or a realistic
regression: numerical kernel/model correctness, `.ninfer` framing/binding, external
schema/report behavior, a small real integration route, GPU lifetime, or a reproduced bug. Do
not add tests for coverage, private file/class shape, getters/constructors, deleted
compatibility, source-string scans, hypothetical failures, or test ceremony, and do not replace
weak verification with low-value tests; state clearly when a relevant check could not run and
why.

Run a focused set of checks sufficient to support the changed behavior and its material claims.
Typical evidence (not a cumulative checklist): documentation changes get an affected
active-link/stale-reference review and `git diff --check`; C++ runtime/API changes get
affected explicit targets and meaningful tests; Python tooling gets `py_compile` and affected
Python tests; `.ninfer` reader/converter/binder changes get affected contract tests and a real
artifact when semantics require it; CUDA math gets an independent numerical oracle at relevant
shapes; new or changed kernels with shared-memory staging, asynchronous copies, or warp-level
synchronization get compute-sanitizer memcheck and racecheck on their tests, and a case in the
`sanitizer` test set when the qwen3.8-27b DFlash2 flow dispatches them; memory/lifetime
changes get the affected execution, with initcheck or AddressSanitizer for a concrete lifetime
risk; performance changes get measurement at the claimed scope, with
attribution tools only when needed; serving changes get affected OpenAI/Anthropic schema tests
and observable request/stream behavior.

The quality gates in `docs/maintainer/code-quality.md` apply to every change in addition to this
evidence. Run the fast unit tests often while working: `./scripts/run-unit-tests.sh --fast`
builds the test targets in the `ninfer-builder` GPU container and runs every CTest except the
few labelled `slow` and the real-artifact Engine tests; without `--fast` it also runs the slow
ones, which is the right check after substantial work. Run the Engine tests
(`./scripts/run-unit-tests.sh --real`, binding `.ninfer` files from `models/`, `/models`, or
`models/weights.env`) only when the change requires them: Engine, runtime, target Program,
KV-cache tiers, speculative decoding, or serving behavior. Focused checks remain the right
evidence during the work. A merge into `master` runs everything, as
`docs/maintainer/merging-to-master.md` specifies.

## Local environment

Conventional project resources (not a per-task checklist): Python 3.11 via `python3`; the
supported artifact is `qwen3_8_27b_nvfp4.ninfer`, a local file placed by the maintainer (for
example in `models/`), with its download source in the README; local directories such as `out/`
are checkout-specific, not a convention; normal build in `build/`; profiler output in
`profiles/ncu/`, `profiles/nsys/`, `profiles/bench/`; hardware/toolchain is RTX 5090, `sm_120a`,
CUDA 13.1; speed and Engine A/B work uses `--kv-dtype nvfp4`. GPU tests and kernel iteration
run in the `ninfer-builder` container, started with `./scripts/dev-setup.sh`. That image is
the Dockerfile `build` stage (`docker build --target build --tag local/ninfer-builder:5090 .`),
not the runtime serve image, and it carries the pinned clang-tidy; the other quality tools are
pinned in `.pre-commit-config.yaml` and installed by `pre-commit`. Use the selected Python 3.11 interpreter explicitly; do not
install or upgrade dependencies unless the task requires it. Never select an artifact by glob,
modification time, or an unqualified "latest" name; large artifacts, source checkpoints, and
profiler outputs are local prerequisites, not things to download or regenerate unless in scope.

## Commits

Create a commit only when the user requests one. Use Conventional Commit-style subjects with
concise lowercase types consistent with repository history: `feat`, `fix`, `perf`, `bench`,
`test`, `build`, `refactor`, `docs`, `chore`.
