# Mistral 5 Nano on the RTX 5090 with one R9700 expert helper

This design explores helper execution for `mistral5-nano/mxfp4-mxfp8`. Its capacity targets
are 2.5 million shared context tokens, up to about 400,000 tokens per request, and 16 concurrent
requests if controlled benchmarks show a worthwhile throughput gain over 12. For current
behavior, see the [helper reference](../docs/maintainer/mistral5-nano-expert-helper.md),
[artifact](../docs/maintainer/mistral5-nano-artifact.md), and
[model](../docs/maintainer/mistral5-nano-model.md).

## 0. Decisions

1. **Formats are the published engine's, unchanged:** MXFP4 experts, MXFP8 GDP and latent projections, BF16 output head, FP8 KV.
   BF16 GDP projections and an 8-bit head are later options and not part of this build.
2. **One R9700.** The code allows a second one without a rewrite (Section 2.4).
3. **Pool: 2,506,752 tokens in VRAM** (96 extents, 13.55 GiB), at most 409,600 per chat. Set explicitly, because `auto` means lanes x
   context. Idle chats go to the RAM tier.
4. **Up to 16 chats.** The code is built for 16; 12 stays the default until a paired run supports 16 (Section 2.5).
5. **All free 5090 memory is one adaptive cache ordered by value** (Section 3.2): the idle KV pages and a small fixed part. It is the key to
   speed, since it decides how many experts are read from RAM and how much work waits for the R9700.
6. **Host RAM holds the coldest experts as their only home,** 8.5 GiB, and about 8 GiB of copies of often used R9700 experts.
7. **The shortcut router hides most of the helper's time.** The request leaves before the mixer runs and
   the answer is needed only after the shared expert.
8. **The helper answers in FP32**, in decode and in prefill.
9. **Reuse the shared mailbox transport** with Nano-specific geometry (Section 4.3).
10. **First gate: the model itself.** Stage 0 runs the published engine unchanged and decides whether the rest is built.

## 1. Formats

### 1.1 Every tensor class

GiB are computed from the tensor shapes. "Extra" is the cost of BF16 over MXFP8.

| Class | Stored | Maker serves | We use | GiB | Extra | Evidence, and its strength |
|---|---|---|---|---:|---:|---|
| Routed experts, trunk (14,336) | MXFP4 | MXFP4 | MXFP4 | 44.63 | none exists | Strong: exact copy, trained with MXFP4 |
| Routed experts, draft head (512) | MXFP4 | MXFP4 | MXFP4 | 1.59 | none exists | Strong: exact copy |
| GDP q, k, v | BF16 | BF16 | MXFP8; BF16 later option | 1.595 | 1.499 | Requires a controlled quality comparison |
| GDP output gate z | BF16 | BF16 | MXFP8 | 0.145 | 0.136 | as above |
| GDP decay and beta logits | BF16 | BF16 | MXFP8, one matrix with the gate | 0.009 | 0.009 | as above |
| GDP output projection | BF16 | BF16 | MXFP8 | 0.145 | 0.136 | as q, k, v |
| GDP convolution, norms, `A_log`, `dt_bias` | BF16 | BF16/FP32 | as stored | <0.01 | - | Strong: exact |
| Latent down and up, trunk | BF16 | BF16 | MXFP8; BF16 later option | 0.127 | 0.119 | Requires a controlled quality comparison |
| Attention q, k, v, o | BF16 | MXFP8 | MXFP8 | 0.205 | 0.193 | Good: the served and trained function |
| Indexer query `wq_b` | BF16 | MXFP8 | MXFP8 | 0.012 | 0.011 | Good: as attention |
| Indexer key and head weights | BF16 | BF16 | BF16 | 0.006 | - | Strong: exact |
| Shared experts | BF16 | MXFP8 | MXFP8 | 0.677 | 0.636 | Good: as attention |
| Dense FFNs | BF16 | MXFP8 | MXFP8 | 0.290 | 0.272 | Good: as attention |
| Router and its bias | BF16, FP32 | same | same | 0.082 | - | Strong: exact, FP32 logits |
| Residual gates, all norms | BF16 | FP32/BF16 | same | <0.01 | - | Strong: exact |
| Token embedding | BF16 | BF16 | BF16 in host memory | 0 (1.50 host) | - | Strong: exact, one row per token |
| **Output head** | BF16 | BF16, FP32 sum | **BF16** | 1.500 | 0.727 | Exact. 8 bit is open: Section 1.3 |
| Draft head's copy of the output head | - | BF16 | NVFP4 | 0.422 | - | The target verifies every draft |
| Draft projection, attention, shared expert, `wq_b` | BF16 | MXFP8 | MXFP8 | 0.069 | 0.065 | Good: served; drafts only |
| Draft latent projections | BF16 | BF16 | MXFP8 | 0.005 | 0.004 | One code path with the trunk; drafts only |
| Attention KV and indexer keys | - | FP8 | FP8 | Section 2 | - | Matches the served format |
| Draft KV | - | BF16 | FP8 | Section 2 | - | Drafts only |
| GDP state, convolution window | - | FP32, BF16 | same | Section 2 | - | Strong: exact |
| Vision | BF16 | BF16 | not loaded | 0 | - | Out of scope |

**Activations.** Decode uses BF16 activations (A16). Prefill uses MXFP8 activations for
MXFP8 matrices. Keeping attention, shared experts and dense FFNs in BF16 instead would cost
another 1.18 GiB; the published model already uses 8-bit weights for those classes.

### 1.2 Later option: BF16 GDP and latent projections

Use the published engine formats as the baseline; qualify BF16 as a separate option.

| | MXFP8, as built | BF16, all GDP and latent |
|---|---|---|
| VRAM | 0 | +1.90 GiB, 610 expert slots |
| Weight bytes read per round | - | +1.9 GB, about +1.3 to 1.6 ms (derived) |
| Speed | - | about 12 to 14% less at C1 with drafting, 10 to 12% less at C12 (derived) |

**What BF16 needs**, compared with the MXFP8 baseline:

| Part | Today | Work |
|---|---|---|
| Converter | `inventory.py` maps the three GDP and two latent matrices to `MXFP8_RULE` | A dense profile: plain BF16 rows for them. Decay and beta become their own object `gdp/decay_beta` [96,3072], the gate `gdp/gate` [1536,3072]. New recipe |
| Validator | Checks MXFP8 codes against the rule | Exact words for the new objects, as for the router |
| Identity | One weights id, `mxfp4-mxfp8` | A second id, proposed `mxfp4-bf16-mxfp8`. The A/B artifact with MXFP8 q, k, v, gate and output uses the same object split under a third id for the study only, `mxfp4-mxfp8-bf16-latent` |
| Binder | `matrix()` accepts MXFP8 only | Binds each of these objects in the format of its identity; any other mix is rejected. `Weight` can already carry BF16, as the embedding does |
| Forward | `project()` always calls `ops::linear`, which has no BF16 route | Dispatch on the weight's format. Two launches for gate and decay/beta, both on the side stream. `gdp_gating` and `gdp_gated_norm` take separate inputs; decay and beta stay BF16 values, as in the maker's model |
| 5090 kernels | `bf16_projection` admits 128, 512 and 262,144 rows at 3,072 inputs | Add [16896,3072], [1536,3072], [96,3072], [768,3072], [3072,1536] and [3072,768], BF16 output. The kernels are templates over the shape. New: input widths 1,536 and 768, and which route each height takes at 1, 2 to 48, and 4,096 columns |
| Tests | FP64 oracle in `test_bf16_projection.cpp` | The six shapes at every route boundary; sanitizers; then a speed sweep by `docs/maintainer/kernel-iteration.md` |

**The A/B.** Three arms on one build: F (BF16 GDP and latent), G (as F, with MXFP8 q, k, v, gate and output)
and D (today's artifact, all MXFP8). G against F decides; D shows what the first run was worth.

1. **NLL** on neutral texts (Section 5.3). Every arm is scored with BF16 activations, as decode runs. The present driver scores by
   prefill, where MXFP8 matrices take 8-bit activations from 192 columns on; that would charge G for something decode never does.
   The driver's `--activations a16` switches that off, and 8-bit prefill is an arm of its own.
2. **Decision tokens** (Section 5.3).
3. **Right answers:** the questions of Section 5.2, the same seeds.
4. **Speed:** C1 with and without drafting, C4, C12 and a 32K prompt, in alternating pairs. Without the helper
   first, and again with it, because the window changes the price.

**MXFP8 is adopted only if all hold:**

- on the neutral texts, the 95% upper bound of its NLL loss against F is below 0.002;
- no text domain has a 95% lower bound of the loss above 0.002;
- no decision class loses beyond its margin;
- its share of right answers is at most 1 point lower (lower end of the interval at most 2 points), and no question is worse by
  10 or more of 25 draws;
- its tool-call JSON is valid as often as F's (Section 5.3);
- it gains at least 8% decode speed at C1 with drafting.

An undecided result keeps BF16. A true loss of 0.0015 would keep BF16; MXFP8 passes only below about 0.001.
The loss on F's own replies is reported and decides nothing.

### 1.3 Later option: the output head in 8 bits

- **Against.** One comment in the fork's [issue #20](https://github.com/mistral/Mistral5-NemoChonk-Preview/issues/20):
  177 code tokens on one B200. Head, GDP and latent at MXFP8 gave +0.0263 NLL and 2 of 3 checks (a tool-call
  JSON failed); without the head it was +0.0078 and 3 of 3. The head was never tested alone, and input
  activations were quantized. The original post of that issue did not quantize the head at all.
- **For.** NVIDIA isolated the head of Nemotron 3.5 on identical hidden states, with activations not
  quantized ([Table 39](https://arxiv.org/html/2610.38095v1)): FP8 kept 98.6% top-1 agreement at a mean KL
  of 0.0013 bits, with 0.78% flips of the stop decision. NVFP4 was about ten times worse. It is another
  model, so it supports the expectation of a very small loss without proving it here.

**Decision:** BF16 by default. MXFP8 would free about 0.73 GiB if it replaces the BF16 matrix.

**Test, if it is wanted.** Weights only. Capture the final hidden states of one trunk once, then
apply both heads to the same states. The trunk is identical, so the model's own numerical sensitivity cancels and a small effect
becomes visible. The neutral texts and sizes of Section 5.3, plus its
decision tokens. Report NLL change, KL, top-1 agreement, stop, reasoning-close and tool-call flips, JSON
syntax tokens, and the rows of the special tokens separately. Accept 8 bit only if all of these hold:

- on the neutral texts, the 95% upper bound of the NLL loss, resampling contexts, is below 0.001;
- no decision class loses beyond its declared margin;
- tool-call JSON validity in real generation is no worse (Section 5.3).

If only special-token rows lose, keep those rows in BF16; that costs kilobytes.

## 2. Memory

### 2.1 Inputs

| Item | GiB | Basis |
|---|---:|---|
| RTX 5090 | 31.84 | Example usable device capacity |
| CUDA context and other allocations | 1.36 | Example budget; measure available memory at startup |
| Dense weights | 5.29 | Section 1.1 |
| Activations and workspace at a 16,384-token prefill chunk | 1.50 | Example budget |
| Helper panels on the 5090 | 0.10 | Estimate, for one helper |
| Reserve | 0.95 | Example budget |
| Page tables of pinned host memory | 0.08 | 2 MiB per GiB (`docs/cli.md`), for 24 GiB of chats and 16.6 GiB of experts; not in the slot counts below, at most 26 slots |
| Per lane: GDP state, round records, logits, counts | 0.035 | 37.95 MB, from `state.h`; 30.0 MB for lanes 13 to 16, because round records stop at 48 columns |
| R9700 bank | 30.0 to 30.7 | Flash-Next's bank less Nano's larger prefill workspace: up to 97 KB per token, 0.37 GiB at 4,096 tokens, against 69 KiB |

**KV per token is 5,805 bytes**, not 5,160 + 1,156. The trunk's eight attention blocks take 8 x 645 = 5,160,
and the draft head's FP8 rows add another 645. One million (2^20) tokens take 5.67 GiB.

### 2.2 Where the 14,848 experts live

| | 12 lanes | 16 lanes |
|---|---:|---:|
| KV pool and lanes | 13.98 GiB | 14.09 GiB |
| Expert slots on the 5090 outside the pool | 2,750 (8.56 GiB) | 2,714 (8.45 GiB) |
| of these, fixed part of the cache (Section 3.2) | 256 | 256 |
| **Homes on the 5090:** draft head 512, trunk | 1,982 | 1,946 |
| **Homes on the R9700** (30.0 GiB) | 9,637 | 9,637 |
| **Homes in host RAM, the tail** | 2,717 (8.46 GiB) | 2,753 (8.57 GiB) |
| Cache slots in KV pages, pool empty | 4,320 | 4,320 |

The table is a capacity calculation, not a prediction of where routes will run. Tail misses
consume link bandwidth, and mirrors and tail copies compete for the same device slots.

### 2.3 Expected speed by pool occupancy

Compare low, intermediate and near-full KV occupancy. As occupancy increases, the expert
cache shrinks. The cost depends on the concentration of routes and on long-context attention,
so vary both independently. Compare concentrated and shifted routing on controlled inputs,
and give each policy the same capacity and demand. Section 3.7 describes the timing model.

### 2.4 Host memory, and room for a second card

Budget host memory separately for embedding and runtime scratch, pinned checkpoint images,
tail experts, mirror staging and retained continuations. Size the RAM tier from the remaining
memory, with headroom for operating-system allocations. Startup must account for the memory
it owns. See the helper reference for the current `--expert-ram-capacity` semantics.

**When idle chats leave VRAM.** Expiry runs while `lendable extents < demand + headroom`
(`idle_lane_policy.h`). The cache policy reports the demand (Section 3.2). Admission may also
move idle state when a request needs its lane or pages. The existing retained-lane order applies.

**The floor is 20 extents, 522,240 tokens or 2.8 GiB** (start value, `--kv-expert-floor TOKENS`). This is an initial tuning value to test in controlled runs. The rule has two steps:

1. **Above the floor,** and only if fewer extents are free than the cache reports as worth having (Section 3.2), an idle chat leaves after 30 s if its last reply ended with text, and after 60 s if it ended with a tool call.
2. **Below the floor,** every idle chat leaves after 15 s, until the floor is reached again.

In both steps, where only time decides, the chat idle longest goes first and the one idle most recently stays, as today. A chat of 100,000 tokens costs about 45 ms when it returns.

| Start option | Default | Applies |
|---|---:|---|
| `--kv-idle-timeout SECONDS` | 30 | above the floor, last reply ended with text. `0` switches all three off |
| `--kv-idle-timeout-tool SECONDS` | 60 | above the floor, last reply ended with a tool call |
| `--kv-idle-floor-timeout SECONDS` | 15 | below the floor |

Evaluate these starting values with the idle-log replay below. The time below the floor may not exceed the other two. The floor is 522,240 tokens by default for Nano with a helper and 0, off, otherwise; it is rounded up to whole extents. An explicit floor without a RAM tier or with `--kv-idle-timeout 0` is refused at startup.

- **Why the ending counts only above the floor:** a tool-ended turn may return quickly. Above
  the floor, a longer timeout can avoid moving that state twice. Below the floor, use the same
  short timeout for every ending.
- **Why text-ended chats do not go first:** that would break "longest idle first", and the estimate shows no useful effect.
- **How the policy knows:** the lane becomes idle before the executor has read the tool calls. So the ending starts as "text", and `complete_success` sets it afterwards through a call of its own, beside `mark_turn_closed`. That call changes neither the idle time nor the
  order. It says "tool" only if there are tool calls and the reply was neither cut off by a limit nor cancelled. A discarded attempt stays "text" until its retry. When a disposable request forks from a chat, that chat becomes idle anew but keeps its ending.

**What it cannot do.** Running requests may use the whole pool. Under active KV pressure the
cache can shrink below its floor. Do not suspend running requests or defer admission just to
preserve expert-cache slots.

The change is small. `IdleLanePolicy` stores when a chat became idle and how its reply ended, instead of a ready deadline; `deadline()`, `expired()` and `due()` take the state of the floor, measured by `lendable_extents()`. A failed copy is tried again after `--kv-idle-timeout`, also below the floor.
A chat makes at most one round trip per turn, so nothing moves back and forth. While one chat is being saved, other expired chats are left out of `deadline()`; otherwise an idle engine would loop without sleeping, as it can today. Its CPU tests cover all three times, the late ending, a fork, an idle engine during a save, the switch between the two steps, the exempt chat, and a chat that returns while its copy is running.

**The idle log.** It is small, always on in the server, and must allow every other timeout to be tried afterwards. So it records **every** idle phase, also of chats that were never moved, and everything that fills the pool. The file is `--kv-idle-log PATH`, by default beside
the request log; it is built on `record_log.h`, which never makes the engine wait. One JSON line per event, with the time in milliseconds on a monotonic clock.

**The binding list of events and fields** stands above `COMMON` in `tools/debug/kv_idle/analyze_idle_log.py`, so that writer and reader cannot differ. In short:

| Event | What it is for |
|---|---|
| `settings` | the three times, floor, headroom, sizes of pool, lanes, state, RAM and SSD |
| `begin` | a request got its lane: which idle phase it ends, where the state came from, restore time and added wait |
| `resize` | reserved pages of a running chat; 0 while it is suspended to RAM |
| `idle` | a request ended: tokens, pages, ending, disposable or not. Written once the ending is known, with the time at which the lane became idle. A fork starts a new idle phase of its parent |
| `move` | an attempt to move: idle time, reason, target, bytes, time, result (`done`, `failed`, `returned`) |
| `forget`, `stop` | the last copy is gone; the server stops |
| `state` | every 10 s and when the rule's step changes: running, waiting, columns, round time |

- **Every line** has a running number, so that lost lines are noticed, and the free pages, free extents, extents held by the cache and its demand.
- **Still to be added there,** because the order for a needed lane or pages and longer times cannot be replayed without it: the arrival time of the request and the reused tokens in `begin`; whether the chat is already saved on SSD, in `idle` and as soon as it changes; and a save that failed.
- **Chat number:** a counter of this process, given to a new chat and carried with its state through VRAM, RAM and SSD. A disposable fork gets its own number and names its parent. After `forget` or a restart a returning chat is new, so its pause is unknown; the
  evaluation counts these cases and does not guess.
- **Phase:** counts the idle phases of a chat. A phase ends with the next `begin`, with `forget`, or open at `stop`. Open phases are counted as "at least this long".
- **Privacy:** no text, no client, no address, no request number. The file is use data all the same: it stays on the host and never enters the repository.
- **Size:** about six lines of 200 bytes per request and at most 2 MB a day of `state`. A failing disk switches the log off with one message and never stops the server.

**Evaluation:** `tools/debug/kv_idle/analyze_idle_log.py`, Python without other packages.

- `report`: pauses by ending, moves by reason, moves that returned within 5, 15 and 60 s, added wait, time below the floor.
- `replay --normal S --tool S --floor-timeout S --floor N`: runs the same rules, including the order for a needed lane or pages, with other values over the recorded events and prints moves, returns from RAM, added wait and extent-seconds missing below floor and demand; `sweep` does it for a grid. Return times and demand are taken as
  recorded, which is an approximation. Longer times than the recorded ones can be tried for every chat that returned; forgotten chats stay unknown. Restore times come from the bytes and the measured rate.
- **Self-check:** with the recorded settings the replay must reproduce at least 99% of the recorded moves, separately for moves by idle time and moves for a waiting request, or the script says that its result is not valid.
- **Tests:** a small invented log with known answers, and the C++ policy and the script on the same invented event list.

**A second R9700 later.** With it no expert is in RAM. It is the answer if more than about 2M tokens are regularly in use, or if speed with 12 to 16
chats matters more than a free card. Four things are built for it from the start:

- a record's home is a table value (5090, helper 0, helper 1, host), not a flag;
- the split takes one mask per helper and writes one packet per helper; the join adds a list of partial sums in fixed order;
- each helper has its own mailbox, bank, queues and time limits;
- the planner takes a list of banks and links, and the value table has one row per helper.

The second card sits at Gen4 x4 behind the chipset. Its packets would take at most 0.3 ms of transfers per round at C16. It would get about 45% of the helpers'
work and not only the coldest experts, because otherwise it would idle.

### 2.5 Sixteen chats

More concurrent requests can improve total throughput at the expense of each request's rate.
With a 2.5M-token pool, 16 equal-sized requests can hold about 156K tokens each on average.

**The measurement that decides:** the finished server, C12 against C16 in eight alternating pairs (about +-2.8%; three would give +-8%), once with short contexts and
once with a full pool. Sixteen becomes the default if total speed rises by at least 10% (lower end of the interval above 5%).
A slope from C8 to C12 in Stage 0 can only warn: above 0.7 ms per chat the gain falls below 10%.

Fix `--kv-capacity` in the benchmark pair so both arms use the same pool.

**What must change:**

| Place | Today | Needed |
|---|---|---|
| `include/ninfer/types.h`, `kMaximumConcurrency` | 12; sizes every array of the executor | 16. Nano's `kMaxLanes` follows |
| Other targets | Use the same constant | A cap of 12 of their own, so their graphs stay as they are |
| `gated_delta_product.h`, `kGdpSnapshotMaxBatch` and `kGdpFoldMaxRows` | 12; three kernel arrays follow | 16; tests at 13 and 16. A static assertion in Nano's `forward.cpp` catches it |
| `causal_conv1d_silu.cpp`, `kMaximumBatch` | 12, shared with other targets, rejected only at run time | 16 with tests |
| Sparse attention (`dsa`) | No limit of 12 found | A test with 16 rows |
| Draft count, `Program::choose_drafts` | Three drafts at any number of chats | **At most 48 columns per round, with and without a helper:** above 12 chats at most two drafts. The R9700's narrow route ends there. On the 5090, more columns read the MXFP8 weights twice and round expert contributions to BF16. Written: `kMaxRoundColumns` and `round_draft_limit(rows)` in `config.h`. Adaptive and fixed drafting are lowered to two for such a round; `--qualify-draft-tokens 3` is rejected at startup above `--max-concurrency 12` |
| Sampler | Its fast route ends at exactly 16 rows | Nothing; more than 16 would not fit |
| Paged-Program adapter, Flash-Next's draft tables | Sized by the shared constant | Sized by each target's own limit |
| Mailbox | 128 columns in the port already | Nothing |
| `serve_options.cpp`, `registry.cpp`, `adaptive_chain.h` (message), `run_serve_concurrency.py`, documentation, `AGENTS.md` | "[1,12]" | A limit per target |
| Nano's Program | Arrays and buffers follow `kMaxLanes` | Budget 0.11 GiB, 36 slots; tests with 16 chats |

### 2.6 The 400,000-token limit and the loop report

A [public model discussion](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/discussions/68)
describes repeated reasoning and tool calls at long context. It does not establish a safe length.
Use controlled long-context cases at 100,000, 250,000 and 390,000 tokens and separately test trimming
old reasoning. Reserve space for the requested completion when choosing a compaction threshold.

## 3. Placement and round protocol

### 3.1 Homes

Every expert has exactly one home, fixed at startup:

- **5090:** the draft head's 512, then the trunk experts with the highest expected use.
- **R9700:** the next ones until the bank is full. **Host RAM:** the coldest, the tail. The file is read only at startup.
- **Balance.** Spread the expected routes outside the primary across layers rather than balancing
  only the number of experts. The objective is to avoid a few layers dominating service time.
- **Expected use** starts from the compiled prior. Optional `--expert-counts FILE` lets the server
  use locally accumulated counts at its next startup (see [serving options](../docs/serving.md)).
  Use a fixed prior for controlled comparisons and keep any server-derived count files out of the repository.
- **Draft head.** A draft step is serial and has almost no window, so its experts stay at home on the 5090 and never enter the cache.
  Without drafting, their 512 slots become homes for trunk experts.

For W independent columns routing to an expert with probability p, its probability of use in
that round is `1 - (1 - p)^W`. Sum over helper-owned experts to estimate distinct records.

Moving homes between the cards at run time stays a later stage.

### 3.2 The adaptive cache

This section is the specification. "Start value" marks a number that the replay (Section 3.3) or a measurement replaces before Stage 5.

#### What it holds

**Slots.** One set of record slots of 3,342,336 bytes: the **fixed part**, F = 256 slots outside the KV pool (start value), and the **extent
slots**, 45 in each of the 96 KV extents that hold no KV. The policy treats both alike, except where stated.

**Entries.** A slot is empty, filling, or holds a copy of one trunk record that is not at home on the 5090. There are two classes:

- **tail copy:** the home is host RAM. Without the copy, the record is read over the link when it is used;
- **mirror:** the home is an R9700, and host RAM has a second copy as the source. Without the mirror the record runs on the R9700.

A copy is never the only one. Dropping it changes a table entry and moves no data.

#### Value

The value of record r is the time per round that its copy saves:

```text
V(r) = u(r) * s(class(r), band)                      microseconds per round
u(r) = A(r) / R                                      uses per round, 0 to 1
A(r) = sum over uses of r     of 2^-((T - t) / h)
R    = sum over settled rounds of 2^-((T - t) / h)
```

- **Use:** r is routed by at least one column of a decode or verification round. Several columns in one round are one use, because the record is
  read once.
- **Clock T:** trunk columns of all settled decode and verification rounds so far; t is the clock when the round settled. Columns and not rounds, because twelve chats bring twelve
  times the evidence per round. Rejected drafts count, since they cost the same time. Prefill and draft steps do not move the clock and are no uses.
- **Half-life h:** 4,096 columns, start value; the replay tries 512 to 16,384. That is 4,096 rounds at C1 and 341 at C12.
- **Implementation:** each use adds g = 2^(T/h) in double precision, and R gets the same g per round. All sums are divided by g when it passes 2^40. No sweep per round is
  needed.
- **Start:** as after a long run at W0 = 3 columns per round: R = h / (W0 ln 2) and A(r) = R (1 - (1 - p(r))^W0), with p(r) the counted share of columns that route to r.
- **After a change of W** the ranking inside a class stays right. Between frequent and rare records it is slightly off for a while, because a frequent record cannot be used more than once per round; the review's simulation found no measurable cost. The size of u lags for about four half-lives; after a rise it is too low, which makes background copies more hesitant.

**Time saved per use, s.** A startup-fixed table with one row for the tail and one per helper, and one column per band of the round's packed trunk
columns W. W and not the number of chats decides, because drafting changes it. The band follows the mean W of the last 64 rounds, so that adaptive drafting does not flip it.

| Start values, us per use | W = 1 | 2 to 3 | 4 to 8 | 9 to 16 | 17 to 32 | 33 to 48 |
|---|---:|---:|---:|---:|---:|---:|
| Tail copy | 200 | 200 | 200 | 200 | 200 | 200 |
| Mirror, helper 0 | 0 | 2 | 4 | 4 | 4 | 4 |

- **Where they come from (derived, not measured here).** A tail read takes 257 us at 13 GB/s; about 57 us are hidden by the mixer. A mirror saves the R9700 5.3 us and costs the 5090
  2 us, and saves nothing where the mixer hides the helper, as at one column.
- **How they become measured values,** in this order:
  1. Stage 2 and 3 measure the inputs: R9700 time and 5090 time by number of distinct experts, one record's read time over the link alone and with packets, and
     the exchange.
  2. The replay fits both rows per band so that the **whole replayed round time** is smallest. The saving of one single use at the present state is not enough:
     one tail read can hide behind the helper, many cannot. Sweep the tail-to-mirror cost ratio
     rather than assuming a ratio from another model transfers.
  3. Stage 4 checks them on the card: the same rounds with k chosen records resident and not, k = 0, 8, 32, in alternating order; the slope of the round time over the number
     of uses is the saving. A fitted value is accepted if it lies within the 95% interval of the slope or changes the replayed time by less than 1%.
  Record the controlled workload and hardware used to fit the table.

#### When a round runs: demand

**Ready slots.** At every round boundary the policy keeps Q = 32 (start value) empty slots anywhere in the cache, outside the staging slots. No resident record is dropped while a round
runs, so the layer currently routed and all later layers see an unchanged table, except for tail records that arrive.

For each MoE block the host waits for the routed ids while the mixer runs, as today. Then, for each routed tail record that is not resident:

1. It takes a ready slot. The copy goes on the **demand stream**, and the expert kernel waits for it through its existing deferral. The record is thus transferred once and stays.
2. **No ready slot left, or the link is taken:** the kernel reads the record through its mapped address, and the copy is not kept. The record's use still counts.

A layer without a missing record would not need the wait. Leaving it out is not built, because it would rarely apply; it comes back only if a measurement shows that the wait costs time.

Each layer keeps its own pinned buffer of routed ids until the round has settled; today one buffer serves all layers in turn. The table column of a layer with new records is uploaded again on the compute stream, as today.

A route to a mirrored record runs on the 5090, and it is missing from the R9700's packet. Which records are mirrored is fixed for the round before its first
split is queued.

#### Between rounds: settle, evict, fill

The host does this after the round's results have arrived, so every reader of the table has finished. Order:

1. **Count.** Read the round's routed ids of all layers from pinned memory; update T, A and R.
2. **Publish** background copies whose event has completed.
3. **Refill the ready slots.** Each new demand copy n uses up one ready slot. If another empty slot exists, that becomes the new ready slot and nothing is dropped. Otherwise the entry v with the lowest value is dropped, n included, and its slot becomes the ready slot. n is
   charged one deadband here, so it must be clearly better than what it replaces. A kept record stays where it landed; nothing moves.
4. **Background copies.** The candidates are all records with a host source that are not resident: tail records and mirrors. The best one is c. It is copied if
   - an empty slot outside the ready slots exists and V(c) x h_r > k, or
   - V(c) - V(v) > max(k / h_r, d) for the entry v with the lowest value, which is then dropped.

| Symbol | Meaning | Value |
|---|---|---|
| h_r | half-life in rounds: h / mean W | computed |
| k | time that one background copy adds to the rounds beside it | 64 us, assumed: a quarter of the transfer. Stage 3 measures it |
| d | **deadband:** one use more or less, s / R for the candidate's s | computed |

**A record that is still being filled** counts as neither resident nor a candidate. It is never the victim v.

**Without a round** (idle engine) the same step 4 runs through `plan_fills`, driven by the existing `service_expert_refill`. **At startup** the cache is filled the same way from the start values at W = 3, the most
valuable records in the fixed part and the highest extents.

Equal values favour the tail copy, then the lower record number. There is no separate second-use rule; payback replaces it.

**Copy streams.** The demand stream carries only demand copies, the **fill stream** background copies, and prefill has streams of its own for staged records and the R9700's answers. The RTX 5090 has one copy engine per
direction, which runs the copies of all streams in turn, and stream priorities do not order copies. So while a prefill step is open or a background copy is queued, a round queues no demand copy. It reads the record through its mapped address
(0.24 ms alone, at most twice that beside a copy), and after the round the record gets a background copy if a demand copy would have stayed. A round's small inputs, masks and results are copied by kernels for the same reason. The records just read in place are copied first, all at once if there are several (at most 4, with mirrors from the bank 8): they replace demand copies, and only prefill's copies wait behind them. Of the others few are queued: **at most one per round, or four if the last round read no tail record** (start values). Copies still running at a boundary count towards that number.
With no active request, copies follow each other without a pause. Background copies pause while a prefill runs and while a chat is restored from RAM. The moves inside the 5090 run on the
compute stream.

#### KV takes pages back

KV needs 5,805 bytes per token, 371,520 per page of 64 tokens. An extent is 26,112 tokens or 151.6 MB, and its 45 slots hold 150.4 MB: one expert per 580 tokens.

**KV has priority and never waits for the host.** `make_room` needs n more extents:

1. The extents are the n lowest ones held by the cache, as today; they need not be adjacent. n = ceil((pages needed - free pages) / 408), and the whole list goes to the policy before any page is returned. This is done so that KV stays at the low end and whole extents become free again.
2. The policy ranks all entries in and outside these extents. The entries that must go are the ones with the lowest value **anywhere**, as many as slots are lost
   beyond the empty ones. Q ready slots are empty again afterwards, so up to Q more copies may go.
3. Valuable entries inside the lost extents move into the slots of worthless entries outside them, by copies inside the 5090 on the compute stream. KV's first write is queued behind them.
4. A background copy into a lost slot is cancelled (see "Order and failures"). The compute stream waits for it, at most 1.0 ms with four queued.

So exactly the least valuable copies are lost, not those that happen to lie there. A record moves at most once per call. Staging slots are in the fixed part and never affected; a ready slot that is lost is
replaced in the same call.

**When the pool fills quickly.** Restoring a 200,000-token chat takes 8 extents, 360 slots. The transfer of the chat takes about 90 ms, and up to 360 moves about 2 ms. A new
400,000-token prompt takes 16 extents. Mirrors that go simply run on the R9700 again from the next round; dropped tail records are read on demand. Nothing thrashes: there is no refill into slots
that KV holds, and the deadband applies to the rest. The other way, 2,500 free slots refill in at least 0.65 s, in about 6 s at four per round of 10 ms, and tail records on
demand at once.

**Pages come back.** `give_back` works as today, highest extent first, with one spare extent. The returned slots are empty. Earlier KV users may still be running, so the ordering rule below applies.

**Demand for idle chats.** The policy reports how many extents are worth taking from idle chats: the records, resident or not, with V of at least 0.22 us per round, less the fixed part, divided by 45 and rounded up. That
limit means 10 us per round for a whole extent, 0.1% of a round (start value). An idle chat of 100,000 tokens blocks four extents and costs 45 ms when it returns, so the exchange pays after about 12 s of decoding.
**Idle state leaves only when the cache needs more extents.** For Nano with a helper, set
`--kv-idle-headroom` to zero by default: the computed demand already describes the worthwhile
extents. Copy payback by itself is too permissive to decide idle retention.
The value is smoothed over the last 64 rounds and changes only when it differs by a whole extent. The floor of Section 2.4 applies beside it.

#### Prefill

- **Prefill does not count** as use and changes no value. One long prompt would otherwise replace what decode needs.
- **It uses tail copies** where they exist. It ignores mirrors: those routes run on the R9700, because the 5090 is the busier card in prefill.
- **Staging.** Chunks of at least the present minimum width copy absent tail records into staging slots, the most routed first, up to 10 per layer and 4,096 tokens, in proportion for fewer, and 128 in all (start value), all in the fixed part. They cross the link while the layer's mixers run, one queued at a time. `begin_staging` returns the list of slots. It empties them in
  this order: empty ones, then the lowest values; valuable entries move into other slots as above, and a running background copy is cancelled. If ready slots are among them, the same plan opens as many elsewhere.
  Short prompts take none.
- **The end of staging** is tied to the prefill by an owning object, so that `end_staging` runs on every exit: end, interruption, cancellation and error. Otherwise the slots would be lost for good.
- In a full pool, 96 of the 256 fixed slots remain for the cache during a long prefill. That is accepted; decode waits then anyway.

#### Order and failures

- One host thread, the Engine's, calls everything. No lock is needed.
- **A slot that is being filled is untouchable.** It is no victim, no source or destination of a move, no ready and no staging slot. The only way out is `cancelled` in a plan. Every plan may use it; only reclaim and staging need to.
  A cancelled record is not resident, the policy forgets the copy, and no `fill_done` follows. Every background copy has its own event.
- **Every plan is carried out in this order:** (1) table entries of dropped and moved records change on the host; (2) the compute stream waits for the events of cancelled copies; (3) the moves run on the compute stream; (4) an event is recorded there;
  (5) KV writes, or new copies.
- **Every slot that becomes empty** (settle, reclaim, staging, `give_back`) may still have readers or writers queued on the compute stream. Therefore the demand and fill streams wait for the latest event of step 4 before
  they write. `end_staging` and `give_back` have no plan, so the residency records the same event on the compute stream right after them. This holds without any assumption about what the host has waited for.
- **Pinned upload buffers of the tables and masks.** An inner prefill chunk returns to the host before the 5090 has read its last table column. The host may therefore never overwrite an upload buffer that is still to be read: there is a ring of
  buffers, each with an event recorded after its upload, and the host waits for that event before it writes the buffer again. This applies to the upload per round and per layer.
  On the 5090 the uploads run on the compute stream after it has joined every earlier split on the side stream, so no split sees a newer mask than its own.
  For this, the event of the routes is recorded after the split, and the first fork of a round comes after the upload. The prefill mask is separate and never changes.
- A failed copy ends the server's work like any other CUDA error. A wrong table entry would give wrong answers without an error, so debug builds check after each boundary that each record has one home and at most
  one copy, that no table entry names a KV page, and that empty slots are unnamed.
- Results may differ in the last bits with earlier traffic, because a mirror moves one term of a sum to the other card. A tail copy changes no bit.

#### Interfaces

Four parts, each with one owner. Only the policy decides; the others carry out its plans. Names are binding, signatures may gain detail.

```cpp
// expert_cache_policy.h: host only, no CUDA, no I/O. Used by the engine and by the replay.
enum class ExpertHome : std::uint8_t { Primary, Host, Helper0, Helper1 };
struct ExpertPlacement {                    // written by the placement planner, fixed
    std::vector<ExpertHome> home;           // per record, layer-major
    std::vector<bool> host_copy;            // helper records with a copy in host RAM
};
struct ExpertSavings { /* us per use: tail and each helper, per band of W */ };
struct ExpertCacheConfig { std::int32_t fixed_slots, extents, slots_per_extent, ready_slots, staging_slots;
                           double half_life_columns, fill_cost_us, demand_min_us; };
struct RoundUse { std::int32_t columns; std::span<const std::int32_t> expert_ids; }; // [10, W] per trunk layer
struct CacheMove { std::int64_t record; std::int32_t from, to; };                    // inside the 5090
struct CacheFill { std::int64_t record; std::int32_t slot; };                        // from host RAM
struct CachePlan { std::vector<std::int64_t> dropped; std::vector<CacheMove> moves; std::vector<CacheFill> fills;
                   std::vector<CacheFill> cancelled; }; // running fills given up; no fill_done follows

class ExpertCachePolicy {
    std::int32_t slot_of(std::int64_t record) const;              // -1: not resident
    std::int32_t claim_demand(std::int64_t record);               // a ready slot, or -1
    CachePlan settle(const RoundUse& round, std::int32_t max_fills); // the policy applies its own limit; 0 forbids fills
    void fill_done(std::int32_t slot);                            // background copies only; settle makes demand copies resident
    CachePlan plan_fills(std::int32_t max_fills);                 // without a round: idle engine, startup
    CachePlan reclaim(std::span<const std::int32_t> extents);     // all extents of one make_room
    void give_back(std::span<const std::int32_t> extents);
    CachePlan begin_staging(std::int32_t count, std::vector<std::int32_t>& slots);
    void end_staging();
    std::int32_t demand_extents() const;
};
```

| Part | Owns | Gives | Takes |
|---|---|---|---|
| **Policy** | values, slots, plans | the calls above | `ExpertPlacement`, `ExpertSavings`, routed ids |
| **Residency** (`ExpertResidency`) | slot memory, host pool, demand and fill streams, events, device tables | `expert_table` I64 [29,512]; `helper_mask[h]` I32 [29,16] for decode with mirrors removed, and a fixed one for prefill; `prepare(layer)` | plans from the policy, in the order above |
| **Helper** (`ExpertHelper`) | bank, mailbox, HIP queues | one round's partial sums | its `helper_mask`; never sees the cache |
| **KV** (`KvExtents`) | pages, extents | `slot_addresses()`, `make_room(pages)`, `give_back()` | `ExpertResidency::reclaim(extents)`, `return_extents(extents)`; both forward to the policy |

A record is in `helper_mask[h]` if its home is helper h and it has no mirror. The split sends exactly those routes, and every other route is local. The Program calls `settle` after a round, then KV
changes, then the next round. Changed device tables are uploaded on the compute stream before every round **and before every prefill chunk**, ahead of the first split. The chunk needs it because staging,
or a reclaim between two chunks, may have moved or dropped a copy that it reads.

**Statistics:** uses by where they were served (home, tail copy, demand copy, mapped read, mirror, helper), copies and moves per round, drops by KV, mean value of what is resident and of the
best absent record, demand extents, host time of `settle`.

#### What must be shown

- **Replay:** better total time than each of today's recency order, decayed counts without weights, and no cache, in the mean of the cases of Section 3.3; and the distance to a bound with
  perfect knowledge of the future.
- **CPU tests:** the invariants above over random sequences of all calls; a reclaim loses exactly the least valuable copies; one long prompt changes nothing; two records of nearly equal value do not swap back and forth; no slot being filled is
  ever reused except through `cancelled`; staging ends on every exit; extents that are not adjacent; a jump from C12 to C1 and back; pool from empty to full in one call.
- **Cost:** `settle` at most 50 us at 16 chats, measured on the CPU; it scans about 10,000 numbers.
- **On the card:** copies equal their source byte for byte, KV takes slots back during a running copy, a reclaim between two prefill chunks with the compute stream held up, and paired rounds with the cache live and frozen.

### 3.3 Replay before building

Use the same policy class for the replay and the engine. `NINFER_EXPERT_ROUTE_TRACE` can
record the call time, layer, packed columns and routed IDs from controlled benchmark requests.
Reconstruct rounds from layer order and distinguish the draft head by its layer index. Cover
single-request and batched workloads with distinct benchmark inputs. Keep traces generated by
live requests out of the repository.

**What is compared:** the cache above; recency as today; decayed counts without weights; no cache; a bound that knows the future. **What is fitted:** the savings table, h, F, Q, staging and the number of copies per round. Fit on one half of
the requests and report on the other. A setting other than the start value is taken only if it gains at least 1% with a 95% interval above zero, resampling requests.

**Free pages are computed, not copied from the trace,** because Stage 0 has its own pool and expiry. The replay keeps a pool of 2,506,752 tokens and moves chats
by the demand rule. Chat lengths and pauses are chosen so that short, medium and long ones occur. Fixed cases with 0.3M, 1M, 1.5M, 2M and 2.5M tokens in use show
the range (settings are fitted on the first three, and the last two must not lose more than 2%), and one case jumps from 0.3M to 2.5M within a minute.

The result is the time per round by the layer model of Section 3.7, with measured curves once they exist. It also answers what share of lookups the tail really gets, which decides about the second card.

Synthetic route draws can test the replay harness. Include correlated bursts when modeling cache
locality: independent draws exercise the code but cannot qualify the policy.

### 3.4 One decode or verification round

Each round has 28 trunk MoE layers and up to 12 x 4 = 48 columns, exactly the limit of the
R9700's narrow route; with 16 chats at most two drafts keep that limit. The HIP work of all layers is queued before the round starts, as for Flash-Next.

```text
5090 side stream   read shortcut -> router -> top 10 -> latent down -> split routes -> publish
5090 main stream   mixer -> write -> read FFN input -> [local experts | shared expert] -> join -> latent norm, up -> write
R9700                                       import -> up -> clamped ReLU^2 -> down -> weighted sum -> respond
```

- **Window.** The routes and the latent input of block b depend only on the streams at its start, so the
  request leaves before the mixer. The answer is needed at the join. Measure the exposed window
  from dispatch to join on the controlled workload, including latent down, split and publication.
- **The host waits for the routed ids in every MoE block,** as today, while the mixer runs (Section 3.2, demand). The R9700's part does not depend on it: mirrors change only between rounds, and the request leaves without the host.
- **Join.** `BF16(local FP32 + helper FP32)`, before the latent norm. The shared expert is separate and stays
  on the 5090. A row without helper routes adds nothing.
- **Local experts** can start beside the mixer as well. They would compete with it for memory bandwidth, so
  this is an A/B in Stage 4, not an assumption.
- **Drafting.** The seed row and the draft steps use no helper. Verification does.
- **Failures** end the round and stop the engine, as today for Flash-Next. There is no silent fallback.

### 3.5 Prefill

One request per MoE layer and sub-chunk of up to 4,096 tokens, so a 16,384-token chunk has four per block. A ring of
two entries, as Flash-Next has, does not work here: request k+2 may be written only after answer k was read, but Nano
routes all sub-chunks first and reads the answers after all mixers. The third request would overwrite an entry in
use, or wait for a join that itself waits for the mixers behind it.

**The ring has four entries,** one per sub-chunk of the largest chunk. The order in block b, with sub-chunks s = 0..3:

| Stream | Order |
|---|---|
| Side | for each s: read shortcut, route, latent down, split. Then the mixers' side work |
| Link | for each s, after its split: copy to entry s; publish. **It never waits for an answer** |
| Main | mixer and write for each s; the first write waits only for the shortcut reads. Then wait for the routes, because the local experts need them, and for each s: read the FFN input; local experts; wait until answer s is in device memory; join; latent norm and up; write |
| Answers | for each s: wait for the publish of s and for the main stream's join of s - 2; wait for the helper; copy the answer into buffer s mod 2 |
| Side, second part | the shared expert of each s, after the main stream's FFN read |
| R9700 | requests strictly in order: wait, copy in, compute; answers leave on its second stream |

The link stream is separate because four copies of 6.6 MB take about 2 ms per block and would hold up the mixers' side work.

The answers have a stream of their own so the primary can run local experts during a return copy.
Two device buffers allow one return to arrive while local work ahead of the other join runs.

**Order on the host.** Streams may share a hardware queue, and a waiting kernel at its head blocks what is behind it. Therefore the host
queues every publish of a block before the first answer's wait, and the join of s before the answer s + 2 that reuses its buffer; on the R9700 it queues every answer copy before the wait for
the next request.

Block b + 1 starts its side work after the main stream's last join of block b, so entry s is always free again. No wait
forms a cycle. The number of ring entries becomes a startup value of the mailbox (Flash-Next keeps two); a chunk with
more sub-chunks than entries is rejected. Four entries take 77 MB of pinned host memory. The R9700 keeps two result buffers of its own, because it
reuses them after its own copy out and not after the 5090's join.

Tests: a block with four sub-chunks, also with all streams on one hardware queue (`CUDA_DEVICE_MAX_CONNECTIONS=1`), chunks of one to three, a helper that answers late, a cancelled round at every
sub-chunk, and a build with two entries that must be rejected.

### 3.6 What crosses the links

| Per column and layer | Decode | Prefill |
|---|---:|---:|
| Latent input, BF16 [768] | 1,536 B | 1,536 B |
| Expert ids and weights | 80 B | 80 B |
| Partial sum, FP32 | 3,072 B | 3,072 B |

One decode token therefore sends at most 45 KB and receives 86 KB over 28 layers, about 10 us of
transfer in all at 13 GB/s; latency dominates. Flash-Next moves 10,320 B per column and layer. A prefill
sub-chunk moves 6.6 MB out and 12.6 MB back per layer, about 0.5 and 1.0 ms. Background copies add 3.34 MB each,
and tail experts that are not resident the same per use.

**Why FP32 in prefill too.** The mailbox has one answer width for both rings, and 3,072 bytes already satisfy its rule of
whole 1,024-byte units. The price is at most about 0.11 s per 32K tokens. It removes the rounding of the answer only: above 48
columns both cards still round each expert's contribution to BF16 before the sum, as today's engine does.

### 3.7 Expected speed

**The R9700's time.** The kernel that serves as the base was measured, whole call with launches, on Flash-Next's
experts at 14 to 221 MB per call. A straight line fits: **14 us + 1.58 us per MB**, or 0.63 TB/s. For Nano that is 5.3 us
per expert. Nano has fewer and larger experts, and two of
them (6.7 MB) lie below the smallest measured call, so this is a prior, not a result.

| Distinct experts | 2 | 5 | 12 | 23 | 45 | 77 |
|---|---:|---:|---:|---:|---:|---:|
| Expected | 25 us | 41 us | 78 us | 136 us | 252 us | 422 us |
| Report limit, 25% above | 31 | 51 | 97 | 170 | 315 | 527 |

**The exchange.** Flash-Next measured 17 to 37 us at one column, 29 us at four and 125 us at twenty, with 10.3 KB per
column over the slower chipset link. Nano sends 4.7 KB over a link twice as fast. Estimate: 17 to 37 us, plus 1 to 2.5 us
for each further column.

**The model behind Section 2.3.** Per layer, after the mixer, take the maximum of the primary
expert time, the helper compute and exchange time not hidden by the overlap window, and the
exposed tail-read time. Add the non-expert portion of the round. Convert round time to throughput
with accepted tokens per round from the same controlled workload. For prefill, separately account
for sub-chunk staging, both cards' kernel times, transfers and any mapped tail reads.

### 3.8 From an answer to the next request

When the helper is on the critical path, the gap between one layer's reply and the next
layer's request adds to round time. A wide mixer projection can occupy the whole primary and
queue the router or publication even when they run on another stream. Profile the reply-to-send
chain with controlled decode batches. Options to evaluate independently:

| Change | Dependency or numerical boundary |
|---|---|
| Higher priority for the side stream | CUDA prefers waiting blocks; it does not interrupt running blocks. Graphs need node-priority instantiation to preserve node priorities. |
| Launch latent down beside routing | Both read the shortcut; partition waits for both. |
| Copy route IDs after publication | The host needs them for the local experts, not for helper publication. |
| Fuse partition and publication | Preserve the payload's happens-before relationship with its ready word. |
| Fuse join and latent norm | Keep the BF16 round between the join and norm. |
| Fuse residual write with its reads | Preserve the residual stream values at their explicit cast boundaries. |

### 3.9 The state update beside the draft step

A verification round records its GDP inputs. After acceptance, `settle_round` folds each row's
accepted columns into its lane's GDP slots. Give the fold its own stream so that independent draft
steps can overlap it. Shared device bandwidth limits the gain.

**What the fold touches.** It reads the round records (`State::round_records`), and reads and writes the convolution and recurrent slots of the rows with accepted
columns. Tail logits and the pending hidden column are copied on the compute stream as before, ahead of the draft steps that
overwrite the logits buffer.

| Who comes next | Reads or writes | Order |
|---|---|---|
| Fold | the records and slots that the round and earlier calls wrote | waits for `fold_ready_`, recorded on the compute stream when the round settles; also for the fold before it |
| Draft steps of the next round | pending hidden columns, embeddings, the MTP head's KV and experts, logits buffer | none needed: nothing in common with the fold |
| Verification of the next round | first use of slots and records in its first GDP mixer | the compute stream waits for `State::folded_` at the start of that mixer, before the fork that lets the side stream write the records' gates |
| The router beside that mixer | block-start streams | none needed |
| Prefill on the same Forward, score | the lane's slots | as verification: the wait is in `gdp_mixer` |
| Prefill step on the other Forward | the lane's slots; a kept lane may continue right after its last round | the Engine's thread makes the prefill stream wait before it starts the worker. The worker never uses the fold's event |
| Pack, unpack, fork, open | slots | the State function makes its own stream wait first, the copy stream included |
| Cancel (close) | only the lane's page table | none needed. The next lane in that slot zeroes it in `open`, after the wait |
| Discarded row (count 0) | nothing | the fold leaves it out |
| A copy to host RAM that still reads a slot | slots | reuse of the lane makes the compute stream wait for the copy; the fold follows the compute stream through `fold_ready_` |
| Failure, teardown | buffers | `Forward::drain` also waits for the fold's stream |

Every wait refers to an event recorded earlier by the same thread, so the streams cannot block each other, on one hardware queue either.
The same kernels run on the same operands, so every bit stays.

**Priority.** The fold has the lowest priority. The GPU usually starts the thread blocks of an earlier kernel first, so at the draft steps' priority the fold would still go before
them. With prefill overlap the rounds' stream is one step above it; without, both have the lowest, the fold then mostly goes first and little is gained.
Beside a running prefill step the priorities would harm: the fold would wait behind that step's kernels, and the round for the
fold. `Program` therefore folds on the compute stream while a prefill step runs (`RoundFold::InOrder`).

Tests: `test_state_fold` holds the fold back and checks every State function against it, without an artifact; `settle` in `test_program_real` compares
rounds, one without drafts, a discard, a cancel with a new lane in the slot, a fork and a continued lane with the same calls on an idle device; `test_overlap_real` continues a lane
in a prefill step right after its round, and compares rounds with both orders of the fold.

## 4. Code

### 4.1 Reuse

| Part | From | Change |
|---|---|---|
| Nano runtime, KV tiers, serving, MTP | Mistral 5 Program | Helper mode beside the single-card residency |
| R9700 expert kernels | `moe_helper_experts.hip` and the grouped route | Reuse the 32-row by 128-input tile with BF16 activations; specialize codec and gate |
| Mailbox, HIP registration | `src/core/expert_mailbox*`, `hip_device*` | Parameterize the activation and result sizes, make prefill scales optional and size the prefill ring at startup |
| Adaptive cache | Nano's KV extent lending and Flash-Next mirrors | Fixed homes; value-based copies as in Section 3.2 |
| Route split, prefill routes and join | `moe_expert_partition.h` | Nano shapes and FP32 partials; mask mirrored records out of helper decode |

### 4.2 New

1. `Mxfp4G32` and `ClampedRelu2` in the R9700 narrow (up to 48 columns, inclusive) and grouped routes, FP32 answers in both,
   geometry as a template parameter.
   Up: 128 row tiles x 6 chunks. Down: 24 row tiles x 32 chunks, split over the four waves of a workgroup.
   Scales are applied in FP32 per group of 32, so the whole range 2^-125 to 2^125 stays exact.
2. The split, local partial and FP32 join for Nano on the 5090.
3. `ExpertHelper` for the Mistral 5 family: bank, tables, per-round HIP work, prefill ring.
4. The placement planner with the local counts file, the adaptive cache, the route trace and its CPU replay.
5. Up to 16 lanes (Section 2.5).
6. Options: `--expert-helper-pci` for this identity, `--expert-ram-capacity` for the copies, `--expert-counts`; startup report and metrics.
7. Contract text: `AGENTS.md` allows a helper only for Flash-Next today.

### 4.3 Shared transport

Reuse the mailbox's pinned backing, bounded waits, cancellation and failure propagation. The
publish stream (decode side stream or prefill link stream) must join at settlement. Prefill
admits only as many outstanding requests as the ring can hold. The receiver reports invalid
packets through its own error line so the CUDA error line retains a single writer. The family
owns expert placement, bank contents and the round schedule; the shared transport owns the wire.

### 4.4 Lessons built in from the start

**Driver queue eviction.** When the kernel unmaps a host page that the R9700 maps, the driver
stops every queue of the process and restarts them later. This is documented in the source for both kinds of
mapping: [`amdgpu_amdkfd_evict_userptr`](https://raw.githubusercontent.com/torvalds/linux/v7.0/drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd_gpuvm.c)
("Evict a userptr BO by stopping the queues if necessary") and
[`svm_range_evict`](https://raw.githubusercontent.com/torvalds/linux/v7.0/drivers/gpu/drm/amd/amdkfd/kfd_svm.c)
("Stop all queues of the process"). Therefore:

- Every host range that is registered with HIP is private anonymous memory with `MADV_DONTFORK` and
  `MADV_NOHUGEPAGE`, pinned by `cudaHostRegister` and then registered with HIP: one type,
  `AnonymousPinnedMemory` (`src/core/anonymous_pinned_memory.h`). These are the two mailboxes, the bank reader's copy buffer of `--expert-mirrors any`, which stays registered while
  rounds run, and the read slots of the bank upload at startup. `cudaHostAlloc` and `cudaMallocHost` memory
  is never registered with HIP: it is shared memory, which compaction unmaps before it finds the pin, and
  each such unmap stops the queues. Without huge pages, no huge page's mapping is split when a neighbouring
  mapping changes, which would invalidate the range for the driver although no page moves.
- The server counts the stops: `KfdQueueEvictions` (`src/core/kfd_queue_evictions.h`) reads the driver's
  queue-eviction events for each helper's card and separates those the driver attributes to registered host
  memory (trigger `USERPTR`) from all others. The throughput line shows both per interval, `/metrics` since
  startup (`docs/serving.md`), and a failed helper round names them. The `userptr` count must not grow.
- The server starts with `HSA_USE_SVM=0` and `HSA_USERPTR_FOR_PAGED_MEM=0`, and refuses to start a helper
  without them. The first alone only swaps one kind of mapping for the other
  ([source](https://raw.githubusercontent.com/ROCm/rocm-systems/rocm-7.2.4/projects/rocr-runtime/libhsakmt/src/openclose.c));
  the second moves ROCr's own buffers into driver memory
  ([source](https://raw.githubusercontent.com/ROCm/rocm-systems/rocm-7.2.4/projects/rocr-runtime/libhsakmt/src/fmm.c)).
  AMD's variable reference lists neither, and the
  [development branch](https://raw.githubusercontent.com/ROCm/rocm-systems/develop/projects/rocr-runtime/libhsakmt/src/fmm.c)
  has changed the second so that it needs the first. In ROCm
  10.0.0, both work as described and the later variable does not exist (source tag `therock-10.0`). Only the exact value `0` counts, and both are read when the driver opens. The Nano helper therefore calls
  `require_hip_driver_memory()` before its first HIP call. Stage 3 confirms the effect on the card. Check the source again after every ROCm update.

**Unrestored KFD suspension.** A GPU reset can leave KFD compute queues suspended. A suspended
queue cannot receive a cancellation or make a runtime stream join return. The watchdog rules are:

- A helper that cannot be joined ends the process. No exception can reach a thread that is blocked in the
  HIP runtime, and unwinding would block in the same runtime, so the mailbox's watchdog thread calls
  `unrecoverable_failure` (`src/core/unrecoverable_failure.h`). The application owns what that does: the
  server logs the cause and leaves with `_Exit` and status 70, without joining, saving or destroying
  anything; programs that install no handler write the cause to stderr and abort.
- With the driver's events a suspended helper ends the process after 10 to 11 s. `KfdQueueEvictions` also
  reads the restore events and knows whether the queues are stopped: the driver counts evictions per process
  and card and runs the queues again after as many restores, and it writes one event for each. Only one kind
  of stop ends the process: a `SUSPEND` eviction that is unrestored for 10 s (`kKfdSuspendRestoreBound`,
  `kfd_suspend_lost`) while, in a round, no response was published. A `SUSPEND` eviction alone is not final:
  the driver restores it after a system suspend (`amdgpu_device_resume`), before a user thread runs again,
  and after the reset of one SDMA queue of any AMD GPU of the host (`amdgpu_amdkfd_suspend` and
  `amdgpu_amdkfd_resume` around the reset in `sdma_v5_0.c`, `sdma_v5_2.c` and `sdma_v4_4_2.c`), which
  suspends every compute process on every card and restores them one after another. Ten seconds cover that
  with a wide margin: a late exit costs seconds, a false one every chat. A restore does not name its
  eviction, so open evictions are counted as suspends and others, and a restore closes an open suspend
  first: a suspend that the driver restored can never stay open, at the price that a later userptr
  eviction and its restore can hide a suspend that was never restored, which then falls to the deadline
  below.
- Every other stop only shows in the log. The driver retries the restore of a userptr eviction every 1 ms
  and of a buffer move every 100 ms for as long as it takes, the wire's own deadlines already tolerate and
  bound such a stall in a round, and an idle server survives one of any length with every chat. The reader
  writes `expert helper <pci>: the kernel stopped the helper's queues for 3.2 s (trigger userptr)` when a
  stop of 1 s or more ends, and once per stop
  `… has kept the helper's queues stopped for 10.0 s (trigger ttm)` when it still lasts after 10 s.
- The watchdog of an open decode or prefill round reads the events once a second, from the round's second
  second on, and the idle Engine once a second, too (`ExpertHelpers::check_queues`), so that an idle server
  restarts by itself and not at its next request. The events are a lower bound: the driver drops what does
  not fit its 8 KiB store, after which no stop is reported until a later eviction, and it writes none for
  the queues it stops after a device memory fault.
- Without the events (no access to them, dropped events, or another cause), the round's deadline remains:
  the watchdog aborts the round after 120 s (decode) or 300 s (prefill), and when the round is still not
  joined 30 s after the abort, or after the Engine began to join it if that was later
  (`kExpertAbortJoinGrace`, `src/core/expert_round_watch.h`), it ends the process the same way. The 30 s
  span every join of the round: the helper's streams, the prefill answers and the CUDA streams. Joins
  outside a round, at startup and in the helper's destructor, have no such watch.
**Damaged memory.** Check the bank after upload and while idle, and fail execution if a partial
sum contains a non-finite value.

**What the documentation does not promise.** Neither vendor documents one host range registered with both
drivers. NVIDIA documents system-scope loads and stores of aligned objects up to 16 bytes on mapped memory
([memory model](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html)),
and says that atomic read-modify-write operations on it are not atomic for other GPUs. The wire uses only
aligned 64-bit loads and stores, and its tests stay the evidence. HIP's stream wait and write functions
are [marked Beta](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hip_runtime_api/modules/stream_memory_operations.html)
and are not used. NVIDIA lists direct peer access for
[Tesla and Quadro](https://docs.nvidia.com/cuda/gpudirect-rdma/), not GeForce, so data goes through host memory.

## 5. Stages

Each stage ends with its check. Before its first GPU run, a reviewer who did not write the code reads the
diff for correctness. Use isolated, controlled GPU runs.

| Stage | Work | Check |
|---|---|---|
| **0. The published engine, unchanged** | On the 5090 and host memory. **It decides whether the rest is built** | Below |
| **1. Replay** | Cache policy and CPU replay (3.2, 3.3). The formats of Sections 1.2 and 1.3 are later options | CPU tests; then the traces of Stage 0 |
| **2. R9700 kernel** | MXFP4 ungated route, FP32 answers, oracle test, bench | CPU test of all 16 codes and all scales. On the card: exact decode, oracle at 1 to 4,096 columns, tanh limit, unequal scales per group, wrong-scale and wrong-tile mutations caught. Then the gate |
| **3. Transport and 5090 Ops** | Mailbox core, geometry, four-entry ring, split, local partial, join | The five fixes present; exact split oracle; FP64 join oracle; word atomicity; reclaim, stalled and cancelled rounds; the four-sub-chunk block; compute-sanitizer; Flash-Next's helper tests unchanged |
| **4. Program** | Homes, cache, decode, verification, prefill, MTP, options. First with a frozen cache, then live | See below |
| **5. Serving** | New counts, picker with the helper, tiers, 2.5M pool, 16 lanes, soak | Engine suite with helper, OpenAI and Anthropic tests, speed at C1, C4, C8, C12 and C16, short and with a full pool (Section 2.5), a soak with memory pressure |
| **6. Later** | Moving homes, cold draft experts on the helper | Each on its own, in real serving |

**Stage 0: establish the primary-only reference.** Run controlled short question, tool-call,
long-context and throughput tests before enabling a helper. Use explicit low and high reasoning
effort; the model cannot turn reasoning off. If factual answers regress, repeat the test against the
BF16 reference to distinguish model behavior from a format change. Record benchmark-only route
traces, request timings and available device and host memory.

**Stage 2 gate: exposed time per round.** Measure the Op's median time, with cold records and launches, at 2, 5, 12, 23, 45 and 77 distinct experts
(1, 3, 12, 12, 24 and 48 columns), and at 36 and 48 columns with the routes of the counts. Compare them with the limits in Section 3.7 as a
report only. The decision uses the replay at 1.5M tokens in use with the measured curve, the upper exchange estimate and the windows of Section 3.4:

| Exposed helper time per round | Go | Stop Stage 4 |
|---|---:|---:|
| C1, no draft | up to 0.5 ms | above 1 ms |
| C1, two drafts | up to 1 ms | above 2 ms |
| C4, two drafts | up to 2 ms | above 4 ms |
| C12, no draft | up to 3 ms | above 6 ms |

In between, homes, the cache and the kernel are revised before Stage 4 is built. The go limits are about 7 to 22% of the expected rounds and
are fixed here, before any measurement. Stage 3 repeats the calculation with the measured exchange. If the traces do not exist yet, the
compiled counts and the half-share case stand in for them. Also report prefill at 4,096 columns with 20, 40 and 80 routes per expert.

**Stage 4 checks.**

- Teacher-forced panels, helper against no helper, both against the reference: the helper's
  distance to the reference stays within the measured variation across chunk sizes of the primary-only baseline.
- One layer at a time: with the same inputs, local plus helper sum equals the single-card sum within the Op's bound.
- Every expert forced onto the helper once, and none, give results within the same bound.
- The cache checks of Section 3.2.
- Idle chats: they leave VRAM exactly by the demand rule of Section 3.2.
- Batched and drafted decoding against single decoding; saved and restored chats continue bit-identically when
  the same experts are local.
- 32K, 128K and 390K retrieval prompts, and the speed of selection with 12 long chats at once.

### 5.1 How to apply the damage method

This section and 5.3 belong to the later options of Section 1. "Arm F" is the BF16 profile and "G" the same with MXFP8 GDP.

Nothing is pruned here and the expert records are exact. Isolate format changes as follows:

- **Reference:** the BF16 profile (oracle B) of `tools/reference/mistral5_nano`, and the served profile
  (oracle A), which is closer to training. Report against both.
- **Arms:** null (F with harmless changes, Section 5.3, which gives the noise floor); GDP MXFP8; latent MXFP8;
  prefill A8; head MXFP8; the final set together. BF16 weights and activations are the base of all of them.
- **Why NLL and not KL:** even an innocuous numerical change can alter the trunk hidden states.
  For a head-only comparison, replay identical hidden states and use KL as an additional measure.
- **Order:** noise floor, then decision tokens, then NLL, then real generation.
- **Limit:** no output of the maker's own server exists to compare with. The harness agrees with llama.cpp, which
  was written independently.

### 5.2 Right answers

Use 80 public or synthetic one-answer questions, with 25 draws each at low and high reasoning
effort. That is 2,000 replies per setting.

- If none is wrong, the true rate is below 0.15% (95% bound), apart from the choice of questions.
- Two builds near 5% errors differ detectably from about 2 points, before allowing for differences
  between questions; intervals therefore resample questions.
- A question that fails in 10 or more of 25 draws is listed by name.

80 questions say little about knowledge in general, so at least 300 further short facts with few draws each
are added. Wrong answers of the unmodified model are its own; no format choice repairs them.

### 5.3 Sample sizes

| Question | Spread used | Sample | What it can detect (80% power, 5% error) |
|---|---|---|---|
| NLL of a trunk format | 0.18 per token (planning assumption; validate in a pilot) | At least 200,000 neutral tokens in 400 to 800 contexts of 250 to 500 scored tokens, four equal domains. A pilot measures the standard error; the sample is then set so that it is at most 0.0006 | About 0.0017 overall and 0.0034 per domain |
| NLL of the head alone | Much smaller, unknown | The same hidden states | At least as good; the goal is a bound of 0.001 |
| Stop, reasoning close, tool-call start | From a pilot | At least 200 positions and 20 contexts per class; aim for 1,000 and 100 | Set after the pilot, before the arms are scored |
| Tool-call JSON valid | Near 0% errors | 1,000 calls per arm | From 0.5% to about 1.8%; 0 errors bound the rate at 0.3% |
| Loops | Rare | 300 replies per arm | 0 events bound the rate at 1% |

- **Domains:** use public or synthetic inputs spanning prose, code, documents and tool calls.
- **Neutral texts decide.** They are written by neither arm: by people, or, for text like the model's own replies, by another model that
  answers the same prompts. A better model scores better here, so this measures quality.
- **Arm F's own replies are only a report.** They are sampled at plain temperature 1, without p-less or min-p, and never by Stage 0, which runs MXFP8.
  On such text the expected loss of another arm is exactly its KL distance from F. That shows how different it is, not whether it is worse,
  and KL does not rank these formats (Section 5.1). Beside it stand the null arms: F with another prefill chunk size, and F with a one-ulp change of the
  embeddings with two seeds. All are shown, and the arm is compared with the smallest.
- **Why many short contexts.** Neighbouring tokens are correlated. With 200,000 tokens and a design effect of 2 the standard error is 0.00056, and a
  harmless MXFP8 passes in about 95% of cases; with a design effect of 5 only in about 60%. A wrong acceptance stays unlikely in both cases.
- **Cost.** Score head hidden states and engine formats with the engine's parity driver, which prefills thousands of
  tokens per second. The PyTorch harness streams layers and is used on a subset of about 16,000 positions to
  tie the engine to the reference.
- Speed runs use pairs in alternating order; the thresholds are fixed before the runs.

## 6. Rejected alternatives

**Two R9700s from the start.** A second bank can avoid mapped host reads at high KV occupancy,
against the cost of an additional card and an exchange with it.

**Warm experts in host RAM, cold ones on the R9700.** This relies on keeping copies of warm
experts in the primary cache. A full KV pool reclaims those copies, forcing mapped reads.

**No helper.** This is the Stage 0 reference. It avoids transports and helper execution, but slow
mapped reads can dominate when more of primary memory is used for KV.

**A smaller pool that parks running chats in RAM.** The engine can suspend a running chat, and moving 200,000 tokens takes 90 ms. But with 1M tokens in VRAM only
about five such chats run at a time, so total speed is that of five chats, and the others wait.

**The hottest experts on the R9700, or KV on it.** The 5090 has the faster memory, and attention would need
an exchange without the shortcut's window.

**8-bit integer activations on the R9700.** They would use the faster 8-bit units, but quantize the otherwise BF16 decode activations. Decode is limited by reading experts, not by arithmetic.

## 7. Open points

1. The real share of tail lookups. Stage 0 records it. It decides whether one card stays enough.
2. The savings table and all start values of Section 3.2.
3. Check loop handling, disk and pause tolerance, request logs and damaged-record detection.
4. Qualify each supported reasoning effort on benchmark inputs.
5. The cost of selection with many long chats at once (Section 2.3). It can be measured in Stage 0 without a helper.
6. Free VRAM of all cards with the helper loaded; the plan uses values from another machine and another model.
