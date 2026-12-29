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
NVIDIA primary GPU, compiled for `sm_120a` and tuned on an NVIDIA GeForce RTX 5090. Flash-Next may use one optional startup-selected gfx1201 expert-compute helper and
Mistral 5 Nano may use up to two, as described below;
this is not a general ROCm port or multi-GPU Engine. Four identities are supported. The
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
head. Primary-only adaptive drafting uses the FX1 table at compact C1–C2 (K3), C3–C5 (K2),
and C6–C12 (K1), bounded by the configured ceiling. It never explores or switches arms at a
fixed batch size except for K0 when no row can draft. With the helper, the online picker uses a
default ceiling of K7 at compact C1–C2 and K5 at C3–C12. Explicit fixed arms remain available.
Complete retained, RAM and SSD continuations include cyclic draft context and pending features.
The helper picker carries one quarter of the preceding turn's hazard evidence only on a same-law
append at the exact committed frontier. Every new request resets draft-temperature calibration
and statistics; live suspension preserves calibrations and request statistics. The helper picker
starts from FX1 priors, uses uniform drafting-arm probes for pooled hazards and adjacent probes
for timing only, and fits clean replay times normalized for excess expert-tail misses. Flash-Next rejects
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
Helper completion joins settled rounds; failures poison execution without fallback, and a round
whose streams cannot be joined ends the process.
Compiled routing counts are placement policy, not artifact metadata or continuation state; they
set the initial placement and the adaptive policy's prior.
Helper-enabled inference/performance qualification remains pending; default execution is unchanged.
The third is `qwen4-35b-a3b/nvfp4-fp8` (Qwen/Qwen4-35B-A3B), qualified on its portable
calibration-free conversion (`docs/maintainer/qwen4-35b-a3b-artifact.md`). It is text only and runs on
the RTX 5090 alone, with no expert helper. Every routed expert is an NVFP4 record in a fixed
VRAM slot, placed once at startup; a host expert tail of the coldest records by a compiled
routing prior exists only when the measured post-capture memory budget cannot hold every record.
Sensitive projections are FP8, the
small control classes BF16, and the token embedding BF16 in mapped host memory. Its external
8-bit n-gram table (`--ngram-table`) stays on disk and is read through the shared paged row store,
with only a small RAM row cache by default and the same opt-in `--ngram-ram-capacity` tier as
Flash-Next. Its shared NVFP4 (or BF16) QSA pool (automatic: every lane's context, capped at the
whole pages that fit beside every routed record and at least one lane's context) serves one to
twelve concurrent requests with the Flash-Next scheduling, retention and RAM/SSD continuation
contract, except that its prefill interrupts at `--prefill-chunk` boundaries.
MTP execution stays disabled; its optional causal DFlash2 companion is the only drafter, chain-only
K0–7 with the adaptive chain controller, and MTP enters the product only if a DFlash2/MTP A/B
shows that it wins.
The fourth is `mistral5-nano/mxfp4-mxfp8` (mistralai/NemoChonk-Nano-95B-A7B-Preview), text only
(artifact in `docs/maintainer/mistral5-nano-artifact.md`, model in
`docs/maintainer/mistral5-nano-model.md`);
it runs on the RTX 5090 alone. Each routed expert stays one native MXFP4 record held once: VRAM
slots taking the device memory left after the weights, KV pool, activations, workspace and a 1 GiB
reserve form a recency cache over a pinned host pool (`--expert-ram-capacity`, default every record
outside VRAM) read through mapped memory, with records neither holds read from the artifact on
demand. Whole 408-page extents of KV pages no request reserves extend that cache as copy slots
holding copies of host records, which the pool drops when it takes an extent back; VRAM and copy
slots share one recency order. A decode, verification or draft call promotes a routed host record
into a free copy slot or in place of the least recently used record: its copy slot, or a spare
VRAM slot, the evicted record moving into the vacated host slot. Prefill reads host records (or
their copies) in place or stages the most-used records in the spare slots for one MoE layer of a
prefill step, whose sub-chunks of at most 4,096 tokens it serves alike. Its GDP and
latent projections are MXFP8. Its sparse-attention (DSA) KV is FP8 only (`--kv-dtype fp8`, the
CLI/server default for this identity) in a shared paged pool (automatic: every lane's context)
serving one to twenty-four requests with the Flash-Next scheduling, retention and RAM/SSD continuation
contract; prefill interrupts at `--prefill-chunk` boundaries. It runs without CUDA Graphs. Its
MTP head is its only drafter (`--spec mtp`, the CLI/server default when the artifact holds it):
chain-only K0–3 greedy drafts (at most K2 in a round of more than twelve requests and K1 above sixteen, which keeps
every round within 48 packed columns) verified as one-hot proposals, adaptive by the chain
controller or fixed; the head's routed experts are a 29th routed
layer of the same record bank and residency, its attention rows are one more FP8 DSA plane set
of the shared pool, and its draft steps read an NVFP4 copy of the output head while verification
keeps the BF16 head. Session-backed eligibility is evaluated for each target prefix, including
the reasoning cap. A verification round is deferred: its lanes advance only when publication
resolves it, and a discarded round leaves them unchanged. Retained, RAM and SSD continuations
include the pending MTP hidden state and the request's drafting evidence. Reasoning effort is
low, high (its default) or max and cannot be disabled. Tool calls and JSON responses follow
mistral-common's grammar after an optional `[THINK]` block (a tool's argument schema is enforced
only when it is strict, a response schema only when strict); EBNF grammars and Vision are
rejected.
Its format has no place for a recovery notice, so it has no clean retries: a short exact loop in
reasoning or tool arguments is cut and the same attempt continues from before it, and a persistent
long loop closes the reasoning once. Units of data (a digit, no letter, or hex byte groups) in
reasoning need 512 repeated tokens instead of 128 and do not close it by the short rule.
Its experimental repeatable `--expert-helper-pci` option adds one or two distinct gfx1201 R9700s
in a HIP-enabled build. Every
routed record then has one fixed home, chosen at startup from the compiled counts or, with
`--expert-counts`, blended with the server's own: the RTX 5090 (the MTP head's experts and the most
used trunk experts), one helper bank, or pinned host RAM. With two helpers the planner targets a
55:45 share of expected lookups in each trunk layer, in flag order and subject to each bank's capacity.
Each helper computes its experts in decode, verification and prefill and returns FP32 partial sums.
On Nano with exactly two helpers, the startup-only `--expert-helper-dispatch serial|paired`
qualifies a paired partition and publish for decode and verification; omission uses serial.
The dispatch modes keep the same packets. The independent startup-only
`--expert-helper-return serial|concurrent[:W]` also requires exactly two helpers when explicit.
It defaults to serial; concurrent return starts at packed width W (default 33, settable 1–48),
after both sends and the local partial. The return mode changes neither FP32 join order nor
prefill or settlement. Bank-backed mirrors use summed ordered polls for serial returns and the
maximum exposed reply wait for concurrent returns, with separate share and refill evidence by
transport and packed-width band when the cutover is enabled.
The RTX 5090 adds the helpers' partial sums in flag order in FP32 before the latent norm; the MTP head never uses it. The rest of the RTX 5090's record memory and the KV extents
no request reserves hold an adaptive cache of host records and of copies of helper-owned records, which
then run on the RTX 5090; its contents follow earlier traffic, so greedy output with a helper can
differ in the last bits between runs. A failed helper round, a non-finite partial sum or a changed
bank record (checked while idle) ends the Engine; there is no fallback. Before final publication,
the round watch can abort at the round deadline (120 s for decode or verification, 300 s for
prefill) and end the process if the joins remain blocked for 30 s after abort or the start of
joining, whichever is later. The 10 s KFD detector applies while that watch is armed and not in
abort grace, and while the Engine is idle: it detects a kernel `SUSPEND` that leaves the helper
queues stopped. For each traffic kind the separate host stall watch fires after 15 s without
progress from any helper or watched wait while helper-dependent inference work is outstanding,
including joins after the last response. It reports the flag-order indices of any helpers still
owing HIP work. It does not watch an abandoned round after a fatal host exception. If a
speculative exception abandons a helper round, a separate watch ends the process after 15 s
without a completed grammar row during the token-mask stream join. That join keeps the request's
output session alive. The first fatal detector to fire determines the exit message. The stall
watches do not cover startup waits such as bank upload or mirror warm-up, or shutdown waits;
the supervisor handles readiness and stop timeouts. The server writes the diagnostic to stderr
before exiting with status 70, so a blocked stderr can delay exit; the CLI uses the default abort
handler. Helper inference and performance qualification is pending; execution without the option
is unchanged.
The startup-only Nano `--routed-prepare host|published` defaults to host during qualification.
Published preparation requires a helper backend and a finalized layout with no host homes and
all enabled MTP records primary-resident. It reads the live generation directly in decode,
verification and drafting, without the host route-ID waits. Both paths count completed routes
before speculative pricing, including discarded work but not failed rounds; prefill is unchanged.
Qwen4-35B-A3B DFlash2 and Mistral 5 Nano MTP share a host controller for adaptive chain width.
Each compact batch selects a width from K0 through the applicable ceiling using per-request prefix
acceptance and measured service times for each shape. The controller occasionally rechecks
alternatives and requires no warm-up. Timing belongs to the Program. Acceptance evidence follows
the logical request through live suspension and resets on a new turn.
The workload is one NVIDIA primary, at most two startup-selected helpers, one resident model
instance, and a startup-fixed one to twelve active requests (one to twenty-four on Mistral 5 Nano). The Engine forms one compact decode batch per round boundary with bounded FIFO
ingress. A short text prefill may interrupt a large prefill at a completed chunk boundary only on a genuinely
available spare lane with its own feasible resources; the suspended owner retains its lane
and state and must advance another chunk before another interruption. With RAM caching enabled, output KV is reserved in windows of at most 8192 tokens. Settled
active continuations may suspend to secured RAM under actual KV pressure and resume on a free lane;
request output limits and logical identities remain unchanged. RAM-off uses completion reservation.
General preemptive continuous batching, priority/QoS scheduling, additional
checkpoint targets, and retargeting to another execution platform are outside the current
product. Optional reasoning-token budgets count newly committed reasoning body IDs across attempts and
KV suspension. At the cap, sampling forces the native reasoning close; total output/context
limits and caller stops retain precedence. Capped requests preserve analysis and disable clean
retries, while cycle escape and framing repair remain active. Per-request `cache_write: false` supports disposable turns that fork coherent cached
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
- `docs/maintainer/qwen4-35b-a3b-artifact.md`: the Qwen4-35B-A3B artifact and external n-gram
  table: inventory, formats, conversion, validation and binding;
- `docs/maintainer/mistral5-nano-artifact.md`: the Mistral 5 Nano artifact: identity, formats,
  inventory, conversion and binding;
- `docs/maintainer/mistral5-nano-model.md`: the Mistral 5 Nano reference specification: model
  mathematics, tokenizer and template semantics, and the oracle the reference harness implements;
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
| `src/targets/qwen3_6` | shared Qwen3.6-family architecture code used by the Qwen3.8-27B target (Qwen3.8-Flash-Next uses only its frontend and output semantics): tokenizer/template and output semantics (including the Mistral v15 dialect: Tekken tokenizer, instruct format and `[THINK]` framing), media preprocessing and MRoPE prompt construction, owning prepared-prompt/output-session types, semantic weight-view schemas, passive Vision definitions, and the fixed planning/Program/Text/Vision/speculative/state/workspace/CUDA-Graph algorithms | target identity, registry entry, artifact binder, target leaf implementation, storage for a live Program instance |
| `src/targets/<package>` | registered checkpoint identities, storage profiles, binder, `LoadedModel`, configuration, populated family model-view values and private leaf payloads, diagnostics, graph frontier values, and exactly three execution-leaf families (attention projection, GDN projection/control, post-mixer); aliases and instantiates the family runtime types | a copied Program, Text/Vision/speculative schedule, workspace composition, state transaction, or graph-capture algorithm; leaf Ops remain in `src/ops` |
| `src/targets/qwen4` | the Qwen4-family runtime: Program (Forward, State, expert residency: the slot cache, or the resident placement behind the leaf's resident-experts trait, optional gfx1201 helper placement/round scheduling behind the leaf's helper trait, the n-gram row codec, hash and resident-tier policy over the core row store, and the PLE row feeder), the model view, and its side of the shared paged-Program `EngineProgram` (`impl/engine/program_adapter.h`: option mapping, startup, disk-identity and memory hooks); compiled once per leaf into the leaf's namespace at the leaf's compile-time geometry (`impl/leaf.h`); the Qwen3.6 family runtime does not apply to its hyper-connected MoE layers, and it reuses the shared Qwen3.6 frontend | target identity, registry entry, artifact binder, `LoadedModel`, geometry values; Ops remain in `src/ops` |
| `src/targets/qwen3_8_flash_next` | the Flash-Next identity, binder and `LoadedModel`, its geometry with the expert-helper trait, the package, and its instantiation of the Qwen4-family runtime | a copied Program or any family runtime code, the Engine scheduler; Ops remain in `src/ops` |
| `src/targets/qwen4_35b_a3b` | the Qwen4-35B-A3B identity, binder and `LoadedModel` (`docs/maintainer/qwen4-35b-a3b-artifact.md`), its geometry (resident experts, no helper) and compiled expert placement prior, the package and its registry entry, and its instantiation of the Qwen4-family runtime | a copied Program or any family runtime code; Ops remain in `src/ops` |
| `src/targets/mistral5` | the Mistral 5 family runtime: Program, State (GDP slots, the shared paged DSA pool, continuation images), Forward, the two-tier expert residency (VRAM recency cache over a pinned host victim pool, extended by copy slots in lent KV extents) or, with a helper, the expert placement, the gfx1201 helper and the adaptive expert cache, and its side of the shared paged-Program `EngineProgram` (`impl/engine/program_adapter.h`); compiled once per leaf into the leaf's namespace at the leaf's compile-time geometry (`impl/leaf.h`); it reuses the shared Qwen3.6 frontend in its Mistral v15 dialect | target identity, registry entry, artifact binder, `LoadedModel`, geometry values; Ops remain in `src/ops` |
| `src/targets/mistral5_nano` | the mistral5-nano identity, binder and `LoadedModel`, its geometry and compiled expert placement prior, the package and its registry entry, and its instantiation of the Mistral 5 family runtime | a copied Program or any family runtime code; Ops remain in `src/ops` |
| `src/runtime` | common contracts, generated-token transaction/publication policy, public Engine PIMPL, and the paged-Program `EngineProgram` (`runtime/engine/paged_program/`): the adapter that maps the ConcurrentExecutor's Program surface onto a family Program whose state is a shared paged KV pool plus per-lane continuation images (request bookkeeping, admission, retention, RAM/SSD tiers, windows, suspension), compiled once per leaf against the Program contract its impl header documents | model mathematics or target state |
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
