# DeepSeek 1214: speed work after pack B (2026-12-22)

B is `spare-2/bm-plus-1gb-downs.json`: 9,543 experts, VQ4B6 or MXB3 gate/up, IQ1_M, IQ2_XXS or MXB3 down.
The baseline is the layer-balanced split on the v9k kernels. Status: plan. The counts option (3.1) and the round timing script (section 5) are written; no GPU ran for any of it.

Labels: **[M]** measured, **[C]** calculated. All gains are whole decode throughput and do not add up.
"Queue n" is line n of `out/sol/deepseek-queue.md`.

## 1. Answer

1. **The largest gain is not a kernel.** The server places experts with route counts made from whole
   transcripts, 89% of them prompt rows. Decode routes differently. Production's own counts of 12-21 and 12-22 confirm it:
   half real counts and half the five kinds of work give **+9% at one to four requests, +7% at eight [C]** on this morning's traffic,
   with the same pack and the same kernels (section 3.1).
2. One launch per projection (already in the next server) adds +0.8 to +1.5% [C, from measured calls].
3. After that the R9700 kernels are the lever: 5% less time per expert is worth +1.6 to +2.4% [C].
4. Prefill takes 17% of busy time in the 12-21 traffic [C from M]. Hiding a fifth of it under decode is worth about
   +1.4%, hiding half +3.6%. Reading Engram rows ahead is the cheap part of that. A mixed forward is not worth
   building: at most about 0.4%.
5. Yielding to decode every 4,096 prompt tokens costs about 0.1% of throughput and cuts the longest pauses
   from 4.6 to 1.2 s (99th percentile) [C]. It gives no extra throughput. The owner chooses the share.

## 2. Where the time of a round goes for B

Method: Monte Carlo of reply routes on the owners that the v9k planner really chooses for B, with the call times measured
on 2026-12-22. The part outside the experts is the planner's whole-round time less its expert time. The 5090 expert
time is a fit of six-expert calls and is probably 15 to 20% too long. Columns 5 to 36 stand for typical drafting.

| ms per round [C] | 1 request | 2 | 4 | 8 | 12 |
|---|---:|---:|---:|---:|---:|
| Token columns | 5 | 8 | 13 | 22 | 36 |
| Outside the experts (attention, dense, routing, draft, Engram) | 6.5 | 7.5 | 9.7 | 14.2 | 14.0 |
| Expert phase, slowest card per layer | 8.2 | 11.1 | 15.6 | 22.5 | 31.3 |
| 5090's part of it | 4.9 | 6.0 | 7.3 | 8.6 | 9.8 |
| Hot R9700 / Cold R9700, exchange included | 7.1 / 7.1 | 10.0 / 9.9 | 14.3 / 14.1 | 21.1 / 20.7 | 29.8 / 29.3 |
| **5090 waits** | **3.3 (22%)** | **5.2 (28%)** | **8.4 (33%)** | **13.9 (38%)** | **21.5 (47%)** |
| Layers where the 5090 is last | 2.6 | 1.2 | 0.2 | 0 | 0 |

The 8- and 12-request columns use constants extrapolated from 13 to 48 columns.

**One R9700's reading time per round [C], ms:**

| | 1 request | 4 | 12 |
|---|---:|---:|---:|
| VQ4B6 gate/up | 2.3 | 5.4 | 12.6 |
| IQ1_M down | 1.0 | 2.5 | 6.0 |
| IQ2_XXS and IQ2_XS, both projections | 0.5 | 1.1 | 2.7 |
| MXB3, both projections | 0.4 | 0.9 | 2.0 |

Exchange, wire and launches are the rest, about 2.5 ms at one request. This table uses the study's stand-in planner, whose
R9700 totals are 7 to 9% lower than the served planner's.

**5090, outside the experts [M]** (Nsight, `03u4n`, one request / four requests, ms per round, kernels only):
large Q5_K projections 3.1 / 3.1, smaller W8 projections 0.8 / 1.0, sparse attention 0.7 / 1.0, activation quantizing 0.6 / 0.6,
mHC 1.1 / 1.2, routing and publishing 0.4 / 0.5. Drafting and sampling take 8.4 / 7.2% of the round, idle time before the
Engram upload 4.5 / 5.1%. B changes none of these.

**5090 expert calls [M]** (`expert_profile_read.py`, six experts, one token): grouping 2.8, gate/up 25 to 53, down 13 to 26,
merge 1.8 us. A second format in a call adds about 11 us, a third about 9. B's 5090 has two or three formats per
projection in every layer. This matters only at one request, where the 5090 is last in 2.6 layers. The profile's counter tables are missing here:
reading them took over 12 minutes of CPU time without a result, and the 5090's expert kernels are worth at most +0.2% now.

**Transfers.** 30 us per layer plus 1.85 us per column in the model: 1.6 ms a round at one request, 2.2 ms at four.

**Check against the old trace [M]:** `03u4n` with the ranked split waited 22% at one request, 39% at four, 46% at eight.

## 3. Ranked changes

| # | Change | 1 / 4 / 12 requests | Answers | Effort | Queue entry |
|---|---|---|---|---|---|
| 1 | Placement counts from real decode rounds and reply rows | about +9 / +9 / +5.6% [C] | Same pack; rounding only | Built, not tested on a GPU | 395, 404, 508, 514; dropped 567 |
| 2 | One launch per projection | +1.5 / +0.8 / +0.2% [C] | Bit-identical [M] | Built, tonight's tests | 1616 onward |
| 3 | Lend idle KV memory to 5090 expert copies | +1.3 / +1.8 / +2.0% per 1.3 GB [C] | Rounding only | Port + gate | 26 (S34) |
| 4 | VQ4B6 gate/up kernel, 5% faster | +0.9 / +1.3 / +1.5% [C] | Bit-identical | Medium, uncertain | DEFERRED "VQ4B6 one-token" |
| 5 | Engram: read ahead in prefill | +0.4..+1.2% of all work [C] | Bit-identical | Small to medium | Follow-up in the main plan, S20 |
| 6 | Engram: better list in RAM | up to +1.4% | None | Data only | 1026 to 1030 |
| 7 | Start both R9700 graphs while drafting | +0.5..+2% [C] | Bit-identical | Small to medium | Nsight report, item 5 |
| 8 | All 3-bit R9700 experts of a layer on one card | +0.8 / +0.5 / 0% [C] | Rounding only | Small | New |
| 9 | mHC and other small 5090 kernels, 5 us less per layer | +1.5 / +0.8 / +0.4% [C] | Usually rounding only | Medium | 30 (S18b, S19) |
| 10 | Picker starts from 1214 times | Start-up only | None | Small | 1388 |
| 11 | MXB3 kernel on the R9700, 10% faster | +0.3 / +0.4 / +0.4% [C] | Bit-identical | Medium | - |
| 12 | Yield prefill at 4,096 tokens | -0.1%, shorter pauses [C] | None | Small to medium | 25, 958 to 962 |

### 3.1 Placement counts

- `kFullRouteCounts1214` counts the 983,091 rows of the v4 collection, 876,285 of them prompt rows (queue 1220).
  In replay mode, prompt rows do not even run in layers 20 to 39 except for the last 128. The counts correlate only 0.65 to 0.69 with the reply routes
  of our collections; the two halves of those collections correlate 0.97.
- I ran the served planner itself with other counts. Counts from half the sessions, judged on the other half:

| Judged on | 1 request | 2 | 4 | 8 | 12 |
|---|---:|---:|---:|---:|---:|
| The lists' mix | +5.8 | +6.5 | +6.0 | +4.6 | +3.5 |
| Coding | +4.2 | +4.6 | +4.0 | +2.9 | +1.9 |
| The last days' work | +3.5 | +3.7 | +3.2 | +2.2 | +1.5 |
| News | +8.9 | +8.4 | +6.8 | +4.9 | +3.9 |
| Mix, half old and half new counts | +4.4 | +4.8 | +4.2 | +3.1 | +2.3 |

- **Real traffic [M]**, read with the owner's OK: 1.05 million decode rounds of 12-21 and 84,000 of 12-22, 09:28 to 09:53, after our own tests. Hits per round
  were turned into router shares. Correlation with the present counts is 0.44 and 0.32, with the five kinds 0.84 and 0.70. The best blend for 12-21
  is coding .42, decompiling .24 and .08 without thinking, News .18, other work without thinking .08, and **nothing** of the present counts.
- The served planner on real traffic, percent of whole decode throughput over the present counts [C]:

| Counts | 12-22 morning, 1 / 2 / 4 / 8 / 12 | 12-21, 1 / 2 / 4 / 8 / 12 |
|---|---|---|
| Five kinds of work (coding 60, News 15, decompiling 15 + 10) | +6.9 / +7.1 / +6.1 / +4.7 / +3.9 | +6.6 / +7.1 / +6.4 / +5.0 / +4.2 |
| Real counts of 12-21 alone | +10.9 / +11.9 / +10.9 / +8.7 / +7.2 | own data |
| **Half real 12-21, half five kinds** | **+9.2 / +9.8 / +8.8 / +6.8 / +5.6** | own data |

  Within 12-21, counts from before 14:00 gave +7.7 / +8.6 / +8.2 / +6.7% on the afternoon, and blended half +7.9 / +8.8 / +8.1 / +6.5%.
- **Cost of a wrong guess**, if all traffic were one kind (1 / 4 / 8 requests). The five kinds' column has seen this data; the real counts have not:

| All traffic is | Five kinds | Half real, half five kinds | Real 12-21 alone |
|---|---|---|---|
| Coding | +4.9 / +5.0 / +3.8 | +4.3 / +4.5 / +3.5 | +1.6 / +1.8 / +1.6 |
| The last days' work | +4.2 / +4.3 / +3.3 | +3.1 / +3.1 / +2.4 | -1.5 / -1.2 / -0.8 |
| News | +9.5 / +7.4 / +5.4 | +8.6 / +7.0 / +5.4 | +7.7 / +6.8 / +5.3 |
| Decompiling | +6.8 / +7.3 / +5.7 | +6.3 / +6.9 / +5.5 | +3.2 / +3.9 / +3.5 |
| Other work without thinking (in no list) | +3.6 / +3.2 / +2.6 | +2.7 / +2.4 / +2.0 | 0.0 / +0.3 / +0.4 |
| What the present counts describe | -5.1 / -5.9 / -5.0 | -5.7 / -6.4 / -5.4 | -8.5 / -8.6 / -6.9 |

- **Choice: half and half.** It is near the best on real days and gains on every kind of work. Real counts alone lose on some work.
- Limits: two days of traffic; 1,136 of B's experts are not in today's pack, so their share comes from the collections; the round model is not yet
  checked for B (section 5).
- **Built and reviewed:** `--expert-placement-counts SHA256:FILE`, branch and build `deepseek-1214-placement-counts`, on top of the next server. The server
  refuses a file with another hash, or one that does not list exactly the pack's experts. The A/B's file is private:
  `placement-counts-20261222/max-1214-c4p.real-and-five.txt` (5e1875a9...).
- **A/B, not run yet:** `out/tmp-prod/deepseek_counts_ab.py`, both placements on one server, 4 pairs of about 16 min, all cards. Its requests are outside
  the counts' data: turns of three sessions from before 12-19, and eight News requests on stories from before 12-21 that no collection uses.
- Hits per round turned into shares per token: a correction for drafts and lanes changes the gain by at most 0.2 points, so the file stays.
- **To qualify again:** the placement changes which card rounds what, so answers can differ. Needed: the pack gate's `correct` (records, three placements,
  Engine tests), `startup` (memory) and `speed`, about 75 min. The gate must first pass the counts file to its servers and P5. The pack, the kernels, the codec gate and saved
  conversations are unaffected. Repeating the quality parts is not needed if `correct` shows the usual distance between placements.
- This also applies to `03u4n` and to the way packs are priced. The planner's lists assumed reply routes at placement, so B's
  forecast against `03u4n` with the served counts is **-2.1 / +2.0%** at 1 / 4 requests, not -3.4 / +1.0%.

### 3.2 One launch only where it helps

B has no R9700 card with only IQ formats. The served planner gives 48 of 80 card-layers two or more gate/up formats. In the model
one launch helps in all of them on average, so a per-layer choice adds nothing for B. Layers with one format pair already
keep today's launches. The two-pair case VQ4B6/IQ1_M + VQ4B6/IQ2_XXS was about even when timed; tonight's `causes` part covers the IQ pairs.
With new counts (row 1) one launch is worth about +1.0 / +0.6%.

### 3.3 Placement by call cost, layer-balanced refinements

- A search with 20,000 trial exchanges and moves, priced with measured starts and per-expert times, accepted about 1,100 and gained
  **nothing**: +0.07% or less between the helpers, -0.07 to +0.04% with the 5090 included. Balance is already as good as this model can see.
- The exception needs many moves at once: all 3-bit experts of a layer on one R9700. The other card then runs one format pair. +0.8 / +0.5%, but half
  of that overlaps with one launch. Do it only together with row 1.
- A perfect split between the R9700s in every single round would give +5.7 / +5.3% over the stand-in planner. Only copies can reach part of it, and there is
  room for 0.11 GB: +0.1% (queue 1704).

### 3.4 What the 5090 could do while it waits

- **Hold more experts.** This is the only large use. Each extra GB is worth +1.0 / +1.4 / +1.5%. The KV pool has 2.64 GB; on 12-21, the
  busiest day logged, at most 66% was mapped and half the time 41% or less [M]. S34 lends the rest. A smaller fixed pool gives the same gain by a restart, but conflicts
  with the owner's wish for about 4M tokens (queue 26).
- **Next layer, sampling, drafting:** no. Each needs the result it waits for.
- **Two half batches in turn:** no below 12 requests. It reads all dense weights twice, about 8 ms, and opens every R9700 call twice.
- **Prefill work:** section 4.

### 3.5 Draft length

B changes the time per column by a few percent, so the best length hardly moves. The server learns times while running. Its starting
table is from the 1017 model: 12.5 ms for one request with three drafts, 15.0 measured on 1214. A 1214 table shortens the learning after a start, no more. Different lengths per
request gained 1 to 10% at four requests in a Qwen4 replay, but need about 18 changed Ops; replay it on DeepSeek logs before building anything.

### 3.6 R9700 kernels

- VQ4B6 takes 41.7 us against 31.4 for IQ1_M in one-token calls, and 77.6 against 71.1 at five. Compiled code says instruction issue and
  shared-memory waits, not the books: early book loading, shared books and vector loads all measured within noise.
- Known small gain: `trim` in the wide kernels, -1.2 to -1.7% per call from 13 columns, about +0.3% at four requests.
- Open lead: the same program takes 38.8 or 43.4 us at one token, depending on the process start [M]. If memory placement decides it, up to 10% of
  one-token calls is free. First test: 12 process starts, logging buffer addresses, 4 minutes on one R9700.
- By `docs/maintainer/kernel-iteration.md` a new VQ4B6 loop needs counter evidence first. There is none for the R9700 yet.

## 4. Prefill and decode: more than time sharing

Existing item: queue 25 and 958 to 962. Goal: the highest throughput over time. The owner chooses from the frontier.

### 4.1 What is idle

**During a prefill step [M]**, 6,348 requests on 12-21 and 440 this morning, times and lengths only:

- A step costs about 90 ms plus 1 ms per 4 tokens. 14,000 tokens take 3.6 s in one uninterrupted step.
- Host Engram gathering takes 15 to 16% of prefill time on 12-21 and 8% for this morning's large prompts. No forward runs then.
- The 5090 waits for the R9700s for up to 33% on 12-21 and 47% for large prompts today. The counter adds both cards' waits, so these are upper limits.
- The R9700s' own idle share in prefill has not been measured.

**During a decode round of B [C]:** the 5090 is idle 22 to 47% (section 2). Each R9700 is idle 34 to 52%, mostly during the dense part of
every layer. The Cold link and the SSD carry little.

A perfect packing of both kinds of work could reach a score of about 1.5. Real work comes in layers that depend on each
other, and both kinds need the R9700s, so 1.03 to 1.15 is realistic at best.

### 4.2 What it is worth for this traffic

Replay of the real arrivals through a scheduler model. "Hidden" is the share of prefill time that costs decode nothing.

| Hidden | Same work done faster | Median / 95% completion |
|---:|---:|---:|
| 0 | 0 | 4.4 / 49.6 s |
| 20% | +1.4% | 4.1 / 46.0 s |
| 50% | +3.6% | 3.6 / 42.5 s |

### 4.3 Ways

| Way | Score over time sharing | Whole traffic | Effort | Answers | Cheapest test |
|---|---:|---:|---|---|---|
| A. Gather Engram rows of the next chunk, and of waiting prompts, while GPUs work | 1.03 to 1.15 during prefill | +0.4..+1.2% | 4 to 6 agent hours | Bit-identical | CPU: replay row reads |
| B. Decode rounds beside a running prefill chunk, on streams of their own | 1.03 to 1.10 | +0.5..+1.5%, and decode never stops | 24 to 32 agent hours (section 4.5) | Bit-identical by design | Stamp both sides of a prefill step (10 min), then replay |
| C. One forward with prompt and decode columns | at most 1.01 | at most +0.4% | Weeks | Rounding | Probe 214dd2b9d, 30 min, ready |
| D. Separate GPU partitions on the 5090 | below 1.03 | about 0 | Weeks | - | Not proposed: shared memory, and both need the R9700s |

**Why C is small.** One forward can save only what one decode round shares with the step. For B the experts of the 20 encoder layers take
3.9 ms at one request and 7.7 ms at four, and the dense weights about 2 ms more [C]. A 4,096-token chunk takes about 1,060 ms, so the score is at most
1.006 to 1.009. Chunks of 256 tokens would raise the share, but then prefill itself is a third or more slower. In the 12-21 traffic this is 50 to 85 s of 22,200 s.

**Does the old model still hold?** Its sign does, its size does not. Its 1.6 to 3.8 ms per round were for the 1017 pack and one-sided layers. The balanced split
and one launch shorten the decode side that sharing could save. The probe also tests that old pack. I would not spend the 30 minutes unless a gap is free.

### 4.4 The frontier

Chunk is the prompt tokens per step, D the decode rounds between steps. Today: 16,384 and 12, and the first step runs at once.

| Chunk, D | Throughput | Longest pause 95 / 99% | First token, median / 95% | Completion, median |
|---|---:|---:|---:|---:|
| today | 0 | 2.8 / 4.6 s | 0.36 / 2.0 s | 4.4 s |
| 4,096, 2 | 0.0% | 1.1 / 1.2 s | 0.36 / 2.1 s | 4.4 s |
| 4,096, 12 | -0.2% | 1.1 / 1.2 s | 0.38 / 2.7 s | 4.4 s |
| 4,096, 25 | -0.4% | 1.1 / 1.2 s | 0.45 / 4.2 s | 4.6 s |
| 4,096, 50 | -1.6% | 1.1 / 1.2 s | 0.77 / 7.3 s | 5.3 s |
| 2,048, 2 | -0.3% | 0.7 / 0.7 s | 0.36 / 2.3 s | 4.4 s |
| 1,024, 2 | -0.9% | 0.4 / 0.5 s | 0.41 / 2.6 s | 4.6 s |
| 512, 1 | -2.1% | 0.3 / 0.3 s | 0.47 / 3.1 s | 4.8 s |

The model has fixed round times per number of requests and puts 40 ms of overhead on each chunk below 4,096; that overhead is a guess from the
fit. All rows are time sharing. Decode-heavy settings lose because fewer requests decode together.

**This morning's case.** One reply decodes at about 187 tokens/s while 14,000-token prompts keep arriving. Each new prompt is one first step, so decode gets almost nothing
for 3.6 s at a time. With 4,096-token steps that also wait their turn:

| D | Decode | Prefill |
|---:|---:|---:|
| 12 | 27 tokens/s | 3,290 tokens/s |
| 25 | 49 | 2,840 |
| 50 | 78 | 2,250 |
| 100 | 110 | 1,590 |

**Order:** (1) make the chunk and "first step waits" selectable, one server for all points; (2) served sweep at 1, 2, 4 and 8 decoding requests over four points,
about 60 minutes on all cards; (3) replay of real arrivals over the best two, about 40 minutes; (4) the owner chooses. Way A can go first and helps every point.

### 4.5 Real overlap: this week's design

**Order: both start at once.** They touch different files except the Engram feeder. Way A is safe and small; way B first needs a probe, not way A.

**A. Engram behind the GPUs.** Today `Program::upload_columns` gathers all rows of a chunk before its first kernel. Layers 1 and 14 use them.

- Gather layer 14's rows while layers 0 to 13 run. This helps every chunk, also short prompts. Gather the next chunk's rows while this chunk runs.
- On 12-21 gathering took 560 of 3,832 s of prefill; two thirds of it belongs to first chunks. Layer 14 alone hides 7%, both together 10% of prefill time [C from M]; this
  morning 5 and 8%.
- Code: `engram_feeder.{h,cpp}` (second staging area, a job per module), `program.cpp` `upload_columns` and `prefill_step`, one wait in `forward.cpp`.
- **Built and reviewed, no GPU run yet:** branch `deepseek-1214-engram-ahead` (85b4adaed). It reads ahead only within a step of up to 16,384 tokens, so no
  decode round meets a read in progress. Tonight's `feeder`, `ahead` and `replay` parts check bit-identical results and time it. Not covered by them:
  restores from RAM and SSD, and full prefill mode.

**B. Decode beside a prefill chunk.** Not one mixed forward, and no hand-made interleaving by layer. The encoder part of a chunk (layers 0 to 19) is queued as today. While it runs,
the worker thread runs ordinary decode rounds on high-priority streams of both kinds of cards; the hardware fills the gaps. The 128-token tail and
the first sample stay exclusive. Each side keeps its kernels, shapes and expert owners, so its results should not change by a bit.

| Part | What it needs | Code |
|---|---|---|
| B1. R9700 side | One mailbox and one stream for decode, one for prefill; today one round of either kind owns both. Failure, cancel and NaN counters per side | `expert_helper.{h,cpp,hip}`, `expert_helper_set.cpp`, `expert_mailbox.cpp`, `partial_fault.cpp` |
| B2. Program | A second, small `Forward` for decode (96 columns, a few 10 MB); own input staging; begin, poll and finish for an encoder chunk; lock on the Engram row store | `program.{h,cpp}`, `forward.cpp`, `engram_feeder.cpp`, `engine_program.cpp` |
| B3. Scheduler | Rounds while a chunk runs; cancel, failure and KV copies at the chunk's end; draft timing ignores overlapped rounds; a limit on overlapped rounds, so the owner can choose the share | `concurrent_executor.h`, options |
| B4. Tests | Bit comparison of both sides with separate runs, faults on either side, race and memory checks, served frontier | tests, gate |

**Main risks.** (1) A layer of a decode round waits behind long prefill kernels: a 4,096-token call holds a card for milliseconds, a decode call needs 0.1 ms. Priority
only acts when running blocks finish. (2) Streams that share a hardware queue can block each other for good, because both sides wait in kernels. The number of
hardware queues must be set and checked (`CUDA_DEVICE_MAX_CONNECTIONS`, `GPU_MAX_HW_QUEUES`). (3) Both need the R9700s, so the gain cannot exceed the idle time.

**Cheapest test that stops B: a probe, 3 agent hours, 15 min on all cards.** A small program runs the existing kernels at real sizes: on an R9700 the 4,096-column expert calls on
one stream and B's 3- and 12-column calls on a high-priority stream; on the 5090 the prefill kernels beside a recorded decode-like graph. Measure both
alone and together. Score = prefill speed kept + decode speed kept. **Stop below 1.05 on either kind of card**, or if a decode call takes more than three times as long. The stamps of one
prefill step (section 5) can run in the same slot and give the idle time of the R9700s.

**Hours** (estimates; no comparable change has been timed):

| Work | Agent hours | GPU |
|---|---:|---:|
| A with tests and review | 4 to 6 | 20 min |
| Probe for B | 3 | 15 min |
| B1, B2 in parallel | 5 to 6 each | 20 min |
| B3 | 3 to 4 | - |
| B4, two reviews, fixes | 8 to 13 | 2 h: correctness 40 min, races 20 min, served frontier 60 min |

A: one evening. B: 24 to 32 agent hours with the probe, spread over three agents about two days, because GPU tests wait for the nights. If the probe runs tonight, B could be
measured in the night from Thursday to Friday at the earliest. The user's "hours, not weeks" is right; my earlier "weeks" was wrong.

### 4.6 Steps of 4,096 tokens with decode between them

**No flag can do it, on v9k or on the next server.** The scheduler code is the same in both.

- `--mixed-forward-rounds N` (now 12) sets the decode rounds between steps. It works on both servers, but the steps stay at 16,384 tokens.
- `--prefill-chunk` sets only the forwards inside a step. It does not let decode in.
- `--mixed-forward-min-tokens 4096`: with less than this left, the rest of a prompt runs without decode between.

Code, the same small patch for either server, 3 to 4 agent hours with tests and review:

1. `--prefill-step N`, 4,096 to 16,384, a multiple of the chunk: replaces `Program::kSuperChunkTokens` in `Program::prefill_step`, and in `prefill_steps()` of
   `engine_program.cpp`, which predicts the number of steps. The rule that keeps the 128-token tail in the last step stays.
2. The first step waits its turn: `start_prefill_lane` prepares the lane and returns without tokens when other requests are decoding and the pace is Shared. It ignores
   the pace today. The scheduler already accepts an empty step, but counts it as one unit of work; the prediction must include it.
3. Tests: `test_prefill_replay_real.cpp` with steps of 4,096 (same state and first token as one step), and scheduler tests for cancel and short prompts.

v9k is sealed, so there it would mean a new build and a new gate. Put it into the next server. It also serves way B, whose chunks are the same steps.

## 5. Small measurements for gaps

| What | Cards | Time | Ready? |
|---|---|---:|---|
| `causes`: IQ pairs with one launch | R9700s | 3 min | Yes, already tonight |
| Next server's `speed` part: one launch in a whole server | all | 20 min | Yes, already tonight |
| Round stamps for B at 1, 4 and 8 requests: checks section 2 | all | 8 min estimated | `out/tmp-prod/deepseek_pack_timing.py`, branch `deepseek-1214-pack-timing`; reviewed, runs after B's `correct` and `speed` |
| The same stamps over one 16,384-token prefill: R9700 idle time | all | 5 min | Needs a small addition |
| VQ4B6 one token, 12 process starts with addresses | one R9700 | 4 min | Bench exists; loop script to write |
| R9700 counters for VQ4B6 gate/up | one R9700 | 5 min | To prepare |
| Mixed-forward probe | all | 30 min | Yes, low value (4.3) |

My order: the counts first, then the stamps for B. Both can change this ranking.

## 6. Left out, and why

- **5090 expert kernels.** 5 us less per layer gives +0.2% at one request and nothing at four. The unmerged down change also changes rounding.
- **Early book loading, vector or shared books, narrow loops, early touch on the R9700.** Measured: no gain or slower.
- **VQ4B6 downs for speed.** No gain with the new kernels (queue 1635). They are a quality question.
- **Copies between the R9700s.** No room in B (queue 1704).
- **More refinement moves in the planner.** Searched, nothing (3.3).
- **Large dense projections.** At 85 to 95% of the read limit. NVFP4 there would change answers.
- **Engram read-ahead in decode.** Tested as S15d and dropped. Way A is about prefill only.
- **Expert exchange over the peer link or a CPU relay.** Priced or tested earlier, no gain (S12o, S14b).

Programs and outputs: `out/sol/speed-after-b/` in the main checkout. No request text in them.
