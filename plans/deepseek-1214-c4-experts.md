# DeepSeek 1214 candidate 4: which experts to keep, and at what precision

Status: 2026-12-21, evening. Target: production from Wednesday 2026-12-23, about 09:00. Baseline: the
production pack `03u4n`. Nothing is encoded yet. The precision test (section 4) started at 21:18; no score
has been read. It extends
the [record-selection draft](deepseek-1214-c4-selection.md) (branch `deepseek-1214-c4sel`).

## 1. Answer

1. **Precision is the bigger lever.** Expert quantization causes most of the known damage. Swapping
   experts at today's precision lowers the missed router share by at most about one point.
2. **Use four codecs, chosen by use.** The most used experts go to the new 3-bit format, the middle to
   the two larger 2-bit codecs, and the least used are removed or stay at the smallest one. At today's
   pack size, this halves the usage-weighted weight error **without missing more experts**:

   | Pack, 82.38 GB of routed experts | Kept | At 3 bits | Missed, coding / decompiling | Weight error |
   |---|---:|---:|---:|---:|
   | `03u4n` today | 9,358 | 0 (227 MXFP4) | 4.3% / 4.5% | about 0.13 |
   | Cautious removal | 8,575 | 1,369 (56 MXFP4) | 4.7% / 4.7% | 0.062 |
   | Middle | 7,850 | 2,020 | 6.3% / 6.4% | 0.045 |
   | Precision first | 6,727 | 3,427 | 9.7% / 9.7% | 0.025 |

   These are **calculations** from the v4 routes and measured codec errors, not behaviour. How many
   experts to give up for precision is the open question, and tonight's mix test answers it.
3. **Keep 56 experts at MXFP4:** the 52 with massive activations and the four measured decision experts.
   The other 171 go to 3 bits and no lower, 127 of them for turn control. Router share understates them, so
   the allocation may not trade them away.
4. **Section 4a now has the leading candidates,** which also protect turn starts and limit the loss of decode speed.
   The text below describes the earlier default, **the list for a removal price of 1.6,** 8,918 experts with 1,101 at 3 bits, encoded with
   today's encoder and tonight's importance data. It misses less of the coding router share than `03u4n` (4.1%
   against 4.3%) and has about half the weight error (0.071 against 0.135). On recent private turns it misses slightly more. A list that
   removes more, such as the middle row, needs proof from tonight's coding part (section 4).
   Do not count on a better 1–2-bit encoder: on an unseen reply session, error feedback was only about 5% better,
   with lower output gain. The large early gains came from prompt text. **Option only:** if tonight's reply-rich
   capture shows about 37% lower errors after all, the lists are rebuilt with them.

   **What the removals cost.** Experts are chosen on evidence, whether or not `cal1` kept them. The default misses
   4.1% on coding and 4.0% on decompiling with thinking, less than today on both, so the removals cost nothing by
   this measure. For News and thinking-off decompiling the routes are not known until tonight's collections finish.

   **Technical fallback** if the packer's new inventory version is not ready: a list that keeps all of
   `cal1`'s experts, which today's format requires (`ladder --core kept`). At a price of 1.6 it has 9,269 experts with 851
   at 3 bits, misses 4.2% on both, and has a weight error of 0.081 on coding. `lists/draft-b1.json` is the 0.8 version, for
   rehearsal. In today's format, `cal1`'s experts that stay in the
   layer's default codecs keep their old bytes, without the new importance.

5. **Coding is a hard limit.** No list may be clearly worse than `03u4n` on coding, whatever its other gains.
6. **Fallback:** if the new codecs do not qualify on Tuesday evening, Wednesday runs `03u4n`.

"Missed" is the share of the full model's router weight that falls on removed experts, on rows that
serving runs. "Weight error" is the squared error relative to the source, weighted by importance and
router share.

## 2. Why precision comes first

- **Turn starts with thinking off.** Chance of visible prose instead of a tool call: full model 0.15,
  pruned only 0.13, pruned and quantized 0.88 (+6.0 log-odds, worse on 8 of 8 functions).
- **Turn-control decisions.** An earlier split gave about 87% to the codecs of kept experts and 13% to
  pruning.
- **A News summary that blames the wrong party.** About 60% quantization and 40% pruning, one story.
- **Pruning alone is cheap.** Archived tests that added experts moved KL by about 0.0045 nats for each
  point of missed share.

Which layers matter most for turn starts is **unknown**: the band test was stopped at layer 11 to free the
cards. The allocation treats all layers alike. If the precision test leaves turn starts unsolved, rerun it.

| Codec | Bytes per expert | Weight error |
|---|---:|---:|
| IQ1_M | 7.7 MB | 0.182 |
| IQ2_XXS | 9.1 MB | 0.110 |
| IQ2_XS | 10.2 MB | 0.082 |
| MXB3_BOOK64 (3 bits) | 14.5 MB | 0.012 |
| MXFP4 (source) | 18.8 MB | 0 |

Errors are from held-out expert planes, measured in the 3-bit work. By error saved per byte, IQ1_M to
IQ2_XXS is the best step, IQ2_XXS to IQ2_XS next, then the step to 3 bits. The step from 3 bits to
MXFP4 saves about a sixth as much per byte as the step to 3 bits, so only proven experts get it.

**Per plane:** gate and up hold two thirds of the bytes and, in this model, two thirds of the error, so
both parts get the same codec. The plane test (section 4) checks that. If it finds one part more
sensitive, `arms.py final --gate-factor` shifts the bytes.

**Free correction:** `03u4n` dropped expert 31:189 to save 8.7 MB. It carries 12–15% of layer 31's
router weight in decompilation reasoning. The new allocation decides from use, over all 384 experts.

**Where a coding loss would come from.** In these test arms, codecs can only improve: no expert gets a worse one, except the 171
that go from MXFP4 to 3 bits. **The lists are different:** they also give thousands of experts a worse codec (section 4a),
which these arms do not test; the arm `worse` does. In the arms, removal is the risk. At the archived
price of 0.0045 nats a point, the extra removals cost coding about:

| Arm | Extra missed share, coding | Expected loss from removal |
|---|---:|---:|
| `book-1000` | 0.5 points | 0.002 nats |
| `book-2000` | 1.8 points | 0.008 nats |
| `book-3000` | 3.7 points | 0.016 nats |
| `book-4000` | 5.9 points | 0.027 nats |

The price comes from smaller changes than these, and two archived swaps of core experts cost more than it
predicts. What the codecs give back is not known yet. In the parts `start` and `coding`, `drop-2000` against
`03u4n` measures the removal part, and `book-2000` against `drop-2000` the codec part.

**Which numbers rest mostly on prompt rows**

- **The v4 importance: 89%.** It counts 984,894 rows equally in every layer, and 876,285 of them are prompt rows.
  Serving never runs most of those in layers 20–39. The codec errors above, all weighted errors in this plan and
  the 3-bit encoding in tonight's test use this importance. Rankings between experts are less exposed, because
  the shares are weighted properly (next point). The 3-bit error is fairly robust: 0.015 without any importance,
  against 0.012. The same check on reply rows is missing for the 1–2-bit codecs.
- **The missed shares: no.** In layers 0–19 a reply row counts four times; in layers 20–39 only reply rows count.
- **The turn-start and turn-control findings: no.** They were scored on the decision rows themselves.
- **Tonight's precision test: no** for its scores, which are KL on reply rows and turn starts. Yes for its 3-bit
  records, as said above. New importance can therefore only change how well a list is encoded, and a bad
  effect of the old data would show in the scores.

After the collection, compute each codec's error again with reply rows only, for some experts per format, and
pass the result to `arms.py final --errors`. If the ratios between codecs move, the list moves too.

## 3. Tonight: collection (RTX 5090)

Router statistics and importance of the **original** model for all 384 experts in each layer.

    cd out/tmp-vw/c4x
    ./collect.sh --until '2026-12-22 08:55'                                      # main, 9 sweeps
    C4X_ROOT=/home/battlefront/ai/deepseek-1214-calib/private/c4x-20261221/news \
        ./collect.sh --until '2026-12-22 08:55'                                  # News, 2 sweeps
    C4X_ROOT=/home/battlefront/ai/deepseek-1214-calib/private/c4x-20261221/offdec2/fit \
        ./collect.sh --until '2026-12-22 08:55'                                  # decompiling, 1 sweep

- **Time:** 2.31 million rows, about 2–3 h; News, 0.54 million rows, about 30–40 min;
  more thinking-off decompiling, 0.18 million rows, about 15 min. Scaled from the last
  collection (1.8 million rows in 89 min).
- **Resume:** each sweep is saved on its own. A stop loses at most one, about 20 min.
- **Memory:** 41.5 GiB available at the start, about 30 of it used.
- **State:** all three sets are built; the second and third wait for their review. The worker passed a two-layer CPU run and a resume. It has not run on a GPU,
  so watch its first layers.

Rows by kind:

| Workload | Prompt | Last 128 of a prompt | Control | Reasoning | Text | Tool call |
|---|---:|---:|---:|---:|---:|---:|
| Coding, thinking on | 705,432 | 30,747 | 2,306 | 70,823 | 1,725 | 22,078 |
| Decompiling, thinking on | 132,841 | 5,190 | 400 | 6,878 | 62 | 4,608 |
| Tool use, thinking off | 156,019 | 35,374 | 2,902 | – | 34,329 | 56,320 |
| Decompiling, thinking off | 55,633 | 2,622 | 202 | – | 586 | 3,223 |
| The same, seven more functions | 156,439 | 8,986 | 613 | – | 520 | 15,619 |
| recent private turns | 144,330 | 4,699 | 317 | 4,988 | 11 | 5,645 |
| News, 188 requests | 313,264 | 23,876 | 1,174 | 86,327 | 42,791 | – |

News has another 72,257 rows of reasoning past the app's thinking budget. The server cuts replies off there, so
those rows are a kind of their own with weight 0. A further 821,059 rows of text from other models run as context and are not counted. `control` rows read
or predict a turn or thinking mark, or open a tool call. The first row of a sequence is kept apart.

**Thinking-off decompiling needed more data.** Its three tasks share a 13,700-token brief, so the 62,269 rows hold
about 35,000 different ones, and only 4,011 are reply rows. The third set adds seven functions from the hosted
full model and 16,752 reply rows. No new hosted requests are needed.

**Other tool use with thinking off has weight 0**, in the choice of experts and in importance: the owner does not
work that way. Its rows stay a guardrail for reading results. They are not used as a fallback, because
every expert also gets the layer mean and the other workloads.

**recent private turns: weight 0.** `03u4n` wrote the replies, so they carry the errors this pack should
remove. Their prompts and tool results add 149,000 rows of current private coding text, but the coding set already
has 736,000. Use them as a cross-check: an expert that they use heavily and the coding set does not
deserves a look.

**Never fitted:** the known-wrong News story and everything that shares its topic or text, the bias
reference titles and stories, the hosted holdout tasks, the News holdout stories, and the functions whose
turns are scored. News topics that are partly about the known-wrong story are left out too.

**How the rows are pooled for importance** (`merge.py`):

- Every workload gets its weight from section 6, whatever its row count.
- Layers 0–19 use all rows, with reply rows counted four times. Layers 20–39 use replies and the last 128
  prompt rows, because serving runs nothing else there.
- What that gives, over the four weighted workloads:

  | Layers | Prompt | Last 128 of a prompt | Reply | Control |
  |---|---:|---:|---:|---:|
  | 0–19 | 58% | 3% | 34% | 5% |
  | 20–39 | 0% | 8% | 87% | 5% |

  For coding alone, layers 0–19 are 60% prompt and 32% reply. Reply rows are 96,932 for coding, 11,948 for
  decompiling with thinking, 20,763 without, and 130,292 for News.
- `control` gets **5%** of each workload. That is a proposal: about 6,000 rows can raise the columns that
  turn control needs, but are too few to stand alone. It covers turn starts, think-close, end of turn and the
  opening of a tool call. Turn starts have no weight of their own.
- The **choice of experts** has no such boost yet: control rows count like other reply rows, under about 1% of a
  workload in layers 0–19 and 1–4% in layers 20–39. Turn-control experts are therefore checked against the
  12-18 list by hand before the list is final: any of them that falls below 3 bits needs a reason.
- The turn-control sums of 12-18 are not added: they come from the same rows. Their expert list is a
  cross-check only.

## 4. Tonight: how much precision (R9700 pair)

    # worktree deepseek-1214-c4-fast, out/tmp-vw/c4x; `start` runs with all nine arms
    ARMS=dosedrop ./run.sh --until '2026-12-22 05:00' coding      # dose plus drop-2000
    C4X_ROOT=…/offdec2/part-1 ARMS=dose ./run.sh --until '2026-12-22 05:00' offdec       # then part-2
    ARMS=dose ./run.sh --until '2026-12-22 05:00' turns start2
    ARMS=dose ./run.sh --5090 --until '2026-12-22 05:00' news

| Part, in this order | Rows it scores | Expected |
|---|---|---:|
| `start`, nine arms | four first turns of thinking-off decompiling | about 75 min |
| `coding`, with `drop-2000` | five coding sessions | about 60 min |
| `offdec2`, two parts | eight thinking-off decompiling functions, 1,024 rows | about 68 and 66 min |
| `turns` | two decompiling sessions; eight turn-control contexts | about 71 min |
| `start2` | four more first turns | about 53 min |
| `news`, on the 5090 | 19 held-out requests; eight about the known-wrong story, reported apart | 48 min by estimate; the arms have not run there |

Expected times on the pair are the launcher's estimates times 1.7, from the first three layers of `start`.

`ARMS=dose` holds `book-1000`, `book-2000` and `book-4000`, and the verdict covers those three. The far end stays in
because it fixes the price of a removal; 3,000 can be interpolated. One function of `offdec2` shares half of
its reply text with the new fit, so that part is also read without it.
No separate conclusion is possible for the News kinds: each has one or two
held-out requests. The exact known-wrong request gets a served check on Tuesday.

`book-1000` to `book-4000` have the size of `03u4n`; `book-0` is 0.73 GB smaller:

| Arm | At 3 bits | Removed | Missed, coding | Weight error, coding |
|---|---:|---:|---:|---:|
| `book-0` | 171, all from MXFP4 | 0 | 4.3% | 0.135 |
| `book-1000` | 1,171 | 601 | 4.8% | 0.077 |
| `book-2000` | 2,171 | 1,310 | 6.2% | 0.055 |
| `book-3000` | 3,171 | 2,018 | 8.0% | 0.040 |
| `book-4000` | 4,171 | 2,723 | 10.2% | 0.027 |
| `drop-2000` | 0 | 1,310 | 6.2% | the price of the removals alone |

The other compressed experts keep today's bytes. The 3-bit records use the format's own encoder choices
and the v4 importance. Experts are chosen from v4 calibration routes only. The eight turn-control
contexts are part of that calibration set, so they are a guardrail and not held-out evidence.

**These arms also remove `cal1`'s experts:** 545, 1,004, 1,402 and 1,848 in the four mixes, and 1,004 in `drop-2000`.
Today's server could not load such packs. For the fallback, `book-1000-core` and `book-2000-core` raise the same
experts and remove only others (`arms.py fallback`).

**Decision rule, fixed before any score was read** (`readout.py --verdict`):

1. An arm fails if a weighted workload's KL is worse than `03u4n` by more than 0.002 nats on average **and** the
   paired 95% interval is above zero. The same double condition applies to more prose at turn starts and to
   think-close or end-of-turn distances that grow by more than 0.1. **Coding has no 0.002 allowance:** worse on
   average with the interval above zero is a failure.
2. Of the rest, only arms that are clearly better than `03u4n` stay: a paired 95% interval must be clear of zero in
   their favour, in weighted KL or in prose at turn starts. If none is left, `03u4n` stays.
3. Among those, the lowest weighted KL wins. An arm with fewer 3-bit experts wins if it is within 0.002 nats
   or if the paired interval contains zero.
4. Without scores for every weighted workload, turn starts and turn control, the result is provisional.

With fewer than four texts the interval comes from blocks of 32 rows. It then says nothing about other texts.

**How to read it.** The drop lists never saw News or thinking-off decompiling, so arms with many removals may look
worse there than a list that knows them. New importance helps the experts that are not raised, which
argues for the smaller of two close numbers.

**From the test to the pack.** The result fixes one number, how harmful a removal is compared with weight
error (`arms.py price`), and that number drives `arms.py final`. New codec errors go in with `--errors`, so a
better encoder changes the list without a new test. The fitted price is rough, so it comes with a 90% range;
build the list at both ends too and prefer what all three have in common. The three packs in section 1 are its output for 1.25, 0.8
and 0.45.

**Choosing the list is a lookup.** `arms.py ladder` writes one list for each removal price, all at the size of
`03u4n`, from the v4 routes:

| Price | Kept | At 3 bits | Missed, coding | Missed, decompiling | Weight error, coding | Coding breaks even with `03u4n` at |
|---:|---:|---:|---:|---:|---:|---:|
| 0.45 | 6,727 | 3,427 | 9.7% | 9.7% | 0.025 | 2.1 |
| 0.6 | 7,240 | 2,647 | 8.0% | 8.0% | 0.034 | 2.7 |
| 0.8 | 7,850 | 2,020 | 6.3% | 6.4% | 0.045 | 4.4 |
| 1.0 | 8,226 | 1,670 | 5.5% | 5.4% | 0.053 | 7.3 |
| **1.15** | 8,449 | 1,472 | **5.0%** | 4.9% | 0.059 | 12 |
| 1.25 | 8,575 | 1,369 | 4.7% | 4.7% | 0.062 | 20 |
| **1.6** | 8,918 | 1,101 | **4.1%** | 4.0% | 0.071 | always better |
| 2.0 | 9,174 | 920 | 3.6% | 3.6% | 0.079 | always better |
| 3.0 | 9,576 | 658 | 3.0% | 2.9% | 0.094 | always better |
| `03u4n` | 9,358 | 0 | 4.3% | 4.5% | 0.135 | |

The price says how harmful a missed point of router share is, compared with the same amount of weight error. The last
column is the measured price above which a list would be worse than `03u4n` on coding, by this linear model. From a
price of 1.6 on, a list misses less than today **and** has about half the weight error, so it needs no trade.

**The default is 1.6.** The coding part must justify a lower price, not the other way round:

1. Rebuild the ladder with the new router statistics and the reply-row codec errors:

       source ../news-score/c3env.sh; C=$R/collection; N=$R/news/collection; S=$R/starts/collection
       $C3_CUDA_PY codec_error.py --collection $C $N $S          # its last line gives --errors
       $C3_CUDA_PY arms.py ladder $R/ladder --routes $C $N $S --errors '…'

   It then shows missed share and error for coding, News and both kinds of decompiling.
2. Take the 1.6 list as the first candidate, unless it then misses more than `03u4n` on coding. In that case take the
   lowest price at which it does not.
3. Run `arms.py price` on the `coding` scores. Move to a lower price only if the **upper end** of its 90% range is at or
   below that price. If the range is wide or lies higher, stay at 1.6.
4. The encode starts when these numbers are in and the owner has approved the list.

If the true price is 0.8, the 1.6 list still brings about 90% of the coding gain of the best list. Prices stay valid
when the lists change.

The 1.6 list from the v4 routes is `lists/draft-coding4.json`; the packer can rehearse with it or with the 0.8 list. For the fallback format, `ladder --core kept` does the same: at 1.15 it
keeps 8,940 experts with 1,088 at 3 bits, misses 5.0% on coding, and has an error of 0.070.

**What tonight's router statistics can change:** which experts are raised, lowered, removed or brought
back, most of all for News and thinking off, which the current choice has never seen. If those workloads
spread over more experts, the best number of 3-bit experts moves down. They do not change the codec
errors or the scores of the arms.

**`03u4n` re-encoded waits** for the reply-rich capture. If the better encoder holds there, score it before the
remaining parts: the same experts and codecs, encoded anew, with nothing dropped. It needs one GGUF per finished layer with all compressed experts of
`03u4n` in that layer, and a list of their IDs. Unfinished layers stay as today. The arms are `full`, `packed` and
`reencoded`; `start` and `coding` take 24 min each by the launcher's estimate, about 40 min each at tonight's rate.

    # DIR holds the encoded layers; R is the private c4x folder. First from deepseek-1214-c4-experts:
    source ../news-score/c3env.sh
    $C3_CUDA_PY arms.py reencode $R/reencoded.json --donor new=DIR
    # then from deepseek-1214-c4-fast:
    ARMS=reencoded ./run.sh --until '2026-12-22 05:00' start coding

**The list for the better encoder** (8,659 experts, 1,206 at 3 bits) depends on the same result. `arms.py listed` turns an output of
`arms.py final` into one arm. Its low-bit codecs differ by expert from today's, so it needs its own encoding: about
7,400 experts, one directory for each 1–2-bit codec. That fits Tuesday, not tonight.

**Speed of the reference, for later.** The cards are only 40–65% busy. From reading the code, not from a profile:
every arm decodes its own experts again for every tile, one expert at a time, waiting for the card each time,
and all states pass through host memory. Decode once for all arms and in batches.

## 4a. Lists that protect turn starts and limit the speed loss

All of this is calculation, except the measured codec times and the four scored turn starts. The router shares
come from the v4 routes and the first two collection sweeps. **These lists are drafts: News has no routes yet**, so they were made
with `--without news`, and thinking-off decompiling has only about 4,000 reply rows. The weights are coding 0.60, decompiling
0.15 and thinking-off decompiling 0.10, with turn control beside them at 0.3 (0.2 in `kept-speed-5`). So coding is about half of what
is weighed, not 60%.

"recent private chats" is missed share / weight error on private turns of the last days, which no list used.

| List | Kept | Both planes at 3 bits | Coding: missed / error | recent private chats: missed / error | Turn control at 3 bits or better / removed | Worse codec than today: experts, coding share | Decode speed, 1 / 4 requests |
|---|---:|---:|---:|---:|---:|---:|---:|
| `03u4n` | 9,358 | 0 (227 MXFP4) | 4.33% / 0.135 | 4.9% / 0.134 | 8% / 8% | 0 | 0 |
| `speed-3` | 9,377 | 752 | 3.80% / 0.106 | 4.9% / 0.103 | 65% / 1.8% | 2,846, 15% | -3.1% / +0.1% |
| **`speed-5` (A)** | 9,190 | 897 | 4.11% / 0.094 | 5.2% / 0.091 | 69% / 1.9% | 2,256, 10% | -4.9% / -2.2% |
| `speed-8` | 9,121 | 901 | 4.22% / 0.084 | 5.4% / 0.083 | 65% / 2.0% | 2,349, 10% | -6.7% / -4.2% |
| `draft-turn` | 8,926 | 1,121 | 4.25% / 0.073 | 5.6% / 0.073 | 59% / 3.1% | 2,808, 13% | -9.0% / -7.6% |
| `kept-speed-3` | 9,571 | 612 | 3.99% / 0.110 | 4.5% / 0.108 | 58% / 1.9% | 3,291, 15% | -2.3% / +1.0% |
| `kept-speed-5` | 9,427 | 726 | 4.18% / 0.094 | 4.7% / 0.094 | 55% / 2.3% | 3,410, 15% | -3.9% / -0.8% |
| **`speed-5-vq4b6` (B)** | 9,131 | 1,163 | 4.20% / 0.070 | 5.3% / 0.069 | 74% / 2.0% | 1,778, 10% | -3.6% / -0.3%, assumed |

- **Coding is not proven to miss less.** On recent private chats, `speed-5` and `draft-turn` miss slightly more than `03u4n` (5.2% and 5.6%
  against 4.9%), and `speed-3` about the same. Their weight error there is clearly lower. `03u4n` wrote those replies, which favours it.
- **Experts in a worse codec.** Without a rule, `speed-5` gives 3,802 experts, with 22% of the coding router share, a worse codec
  than today. All of them go from an IQ2 codec to IQ1_M. Now no expert in layers 38-39 may, and the coding share on them is limited
  (`--worse-limit`). At a 5% speed loss the limit is almost free: 22%, 15%, 10% and 5% give a coding error of 0.092, 0.093, 0.094 and 0.095
  and miss 4.0%, 4.1%, 4.1% and 4.3%, at the same speed. At a 3% loss it costs more: 10% would lower turn control at 3 bits from 73%
  to 60%, so `speed-3` has 15%.
- **B uses the new 1-bit format, VQ4B6,** at IQ1_M's time for a byte and 0.70 of its weight error. The planner then uses no IQ1_M, replaces
  nearly all IQ2_XXS too, and spends the gain on 266 more experts at 3 bits. Coding error falls by a quarter at the same speed. With
  an error of 0.65 of IQ1_M's the list is the same within 1%; with 0.77 it keeps about 1,000 IQ2_XXS gate and up planes and its coding error is 0.074.
- **Speed** is the packer's model with its balanced split and the codec branch's cost factors, MXB3 allowed on the R9700s and MXFP4 on the
  5090. Differences under 2 points mean little. `speed-5-vq4b6` cannot start if MXB3 has to stay on the 5090.
- **The limit costs coding precision, not coverage.** Turn control is concentrated: 600 experts, 15 a layer on average, carry 69%
  of its router weight. They are rare elsewhere, so raising them costs little time. Busy coding experts are what costs.
- **The 56 MXFP4 experts at 3 bits:** about half a point of speed and 0.24 GB. Spent on other experts at the same speed limit, that lowers
  the coding error of `speed-5` from 0.0936 to 0.0920 and changes no missed share. `ARMS=native56` tests it: the list as it is, the same with
  the 56 in MXB3, and the list chosen anew with them in MXB3.
- **One plane at 3 bits is no cheaper way in:** it brings half the gain for half the bytes and time.

**What the turn-start scores say.** Four rows, so a lead only. The prose log-odds fall from +3.3 (`03u4n`) through +0.9,
+0.1 and -1.7 to -2.3 as 1,000 to 4,000 experts are raised; the full model has -2.9. They follow the share of
turn-control weight at 3 bits closely, but just as closely the share of all thinking-off rows, or of coding rows. The
arms raise all of these together, so they cannot tell which one matters. For the speed lists the readings disagree:
about -2 if turn-control rows decide, about +1 to +2 if all rows do. **The `start` unit with `ARMS=raises` separates them**
(about 35 minutes on the R9700 pair). Its arms hold the 3-bit experts and removals of `draft-turn` and of the first versions of `speed-0` and `speed-5` (commit
8cbc75751), before the limit on worse codecs.
No speed list should replace `draft-turn` before that.

**How `raises` is read, written on 2026-12-21 at 23:10, before any of its scores was read.** The measure is the mean prose log-odds of
`raise-speed-5` over the four `start` rows, and the paired difference from `raise-draft-turn` on the same rows. `start2` is read the
same way, and then all eight rows together; the eight decide.

| | If turn-control rows decide | If all rows of a workload decide |
|---|---:|---:|
| Predicted `raise-speed-5` | -2.3 to -2.8 | +1.0 to +1.5 |
| Predicted `raise-draft-turn` | -1.1 to -1.3 | +0.7 to +1.1 |
| Predicted difference | about -1.3 | about +0.4 |

- **Turn-control rows decide** if `raise-speed-5` is at or below -1.5 and below `raise-draft-turn`. Then the `speed-5` recipe goes forward.
- **All rows decide** if `raise-speed-5` is at or above 0. Then a list with more experts at 3 bits goes forward: the `draft-turn` recipe,
  rebuilt with every workload, at the speed loss that needs.
- **Anything else is open:** a value between -1.5 and 0, or one at or below -1.5 that is not below `raise-draft-turn`. Then the middle goes
  forward: the `speed-5` recipe with the speed limit raised to 8%, which is the best mix of both under either reading. It is not taken as
  proof of either.
- The result says nothing about the worse codecs, which these arms leave out, and `coding` stays the hard limit in every case.

## 4b. The plane test, and what it may change

Written on 2026-12-21 before the test had run. The two arms `gate_up-1500` and `down-3000` spend the same bytes and remove the same
experts as `book-1000`. The lists assume that an error in any plane harms alike (a gate factor of 1).

- **Equal scores do not mean equal sensitivity.** At a factor of 1, `gate_up-1500` should be the better arm by 0.009 of weight error,
  because the most used experts come first. Equal KL would mean a factor of about 0.79.
- **Estimate:** `arms.py plane-factor` fits coding KL on the error of gate and up, the error of down and the missed share, over all arms scored on the
  coding rows. A second estimate uses only the two plane arms and `book-1000`.
- **Rule.** The factor changes from 1 only if its 90% range leaves out 1, the second estimate is on the same side of 1, and better
  planes help in both estimates. Then the lists use the measured factor, but at least 0.5 and at most 2.
- **Then A and B are rebuilt** with `--gate-factor` and otherwise the same inputs. A rebuilt list replaces the old one only if it lowers coding
  error plus 1.6 x missed share by at least 2% at the measured factor, and still misses at most 4.33% on coding.
- **Only coding decides.** Turn starts are shown beside it.

**These scores come from the v4 holdout** (first coding panel). Values without it and the effect on decisions: section 4l.

**Result (2026-12-22, 03:07): the lists stay.** On the 640 coding rows `gate_up-1500` gains 0.0180 KL and `down-3000` 0.0066. The
difference is 0.0113, with a 90% t interval over sessions of 0.0036 to 0.0191.

- **Factor:** 2.4 (2.0 to 4.5) from the plane and dose arms, 3.8 (from 2.7, open upwards) with the VQ4B6 arms. By the rule it becomes 2.
  The second estimate agrees with the raw scores (2.7), but has the wrong sign if each run is set against its own `packed`.
- **Rebuilt with factor 2,** B with 1 GB more has 1.0% less error plus missed share, below the 2% that the rule asks for. The fitted KL
  gain is 0.0006, and turn control falls from 63 / 67% to 59 / 62%.
- **Noise:** `null` alone has a KL of 0.0060, and `packed` had 0.0568, 0.0583 and 0.0613 in three runs.
- **Next pack:** the factor of 2.4 (`--gate-factor 2.4`), the fit of the plane and dose arms, may be used only after it is measured again on sessions outside the holdout (4l). The rule's cap of 2 was for
  Wednesday's lists only.

## 4c. The test of VQ4B6, and what the coding part showed

**These scores come from the v4 holdout** (first coding panel). Values without it and the effect on decisions: section 4l.

**The coding part (640 rows of 5 sessions, 2026-12-21).** KL to the full model on coding:

| Arm | Weight error | Missed | KL |
|---|---:|---:|---:|
| `03u4n` | 0.135 | 4.3% | 0.0568 |
| `book-1000` | 0.077 | 4.8% | 0.0430 |
| `book-2000` | 0.055 | 6.1% | 0.0411 |
| `book-4000` | 0.027 | 10.2% | 0.0445 |
| `drop-2000` | 0.132 | 6.1% | 0.0598 |

`arms.py price` gives 1.02 with a 90% range of 0.42 to 1.40. The linear model fits all five arms within 0.0006: KL
rises by 0.247 for each unit of weight error and by 0.0025 for each point missed. Five sessions are few, so the range is
probably too narrow. A price of 1.4 would be allowed by the rule in section 4. It changes the predicted KL on coding by
less than 0.0005, so the lists stay at 1.6.

**The arms** (`encode_vq4.py`, then `arms.py vq4`): `03u4n` with the IQ1_M planes of its most used experts in VQ4B6, all
of them (`vq4`), only those of gate and up, and only those of down. They show the format's effect on the model's
output. They run weights in full arithmetic, so they do not show the effect of the kernels' 8-bit activations.

**How the result is read, fixed before the scores.** The model predicts that KL on coding falls by 0.247 times the drop in
weight error, which `arms.py vq4` prints. The gain is the KL of `packed` minus that of `vq4` on the same coding rows, with a
90% range over sessions.

- **Confirmed:** the gain is at least half of the prediction, and its range is above zero. B stays as it is.
- **Clear harm:** the whole 90% range lies below zero. Then A is recommended, whatever B's
  calculated gain; the owner decides with the numbers.
- **Open:** anything else, also a small negative gain with a range across zero. It neither confirms nor refutes the format. B
  stays a candidate, the page for the owner says that its gain is calculated only, and Tuesday evening's direct
  comparison of B's pack with `03u4n` decides.
- **What to expect** (calculated from the paired rows of the coding part, before the scores): with 1,717 experts the
  predicted gain is about 0.005, and the 90% range about 0.003 to 0.004 to each side. If the prediction is right, the result
  is "confirmed" with a chance of about 70% to 95%; if VQ4B6 brought nothing, "confirmed" by chance in under 10%. Five
  sessions are few, so the real range may be wider.
- **News as a second set:** `packed` and `vq4` on the 27 held-out News stories. Only the range over stories is read there, because the
  prediction was made for coding. "Confirmed" needs the coding part. Clear harm on News alone makes the result open, not refuted.
- `start` is a guard: if `vq4` opens with prose more readily than `packed` on most of the four rows, the result is at most
  open.
- The two single arms only say whether one of the planes falls short. They change no list by themselves.
- `vq4f`, added before the scores: `vq4` with error feedback on gate and up, as B's encoder does it, for the experts that
  were ready. It shows whether feedback helps further; the verdict on the format rests on `vq4`.

## 4d. Weights of the lists, and VQ4B7 (2026-12-22)

**recent private chats gets 10 of coding's 60 points** (`arms.LIST_WEIGHTS`), in both lists and in the importance. Its sessions use
experts that the other coding rows hardly use. Lists were chosen on one half of its tasks and measured on the other:

| Missed | `03u4n` | B without it | B with 10 points |
|---|---:|---:|---:|
| Half B, chosen on half A | 4.29% | 4.38% | 4.09% |
| Half A, chosen on half B | 5.45% | 5.62% | 5.27% |
| Coding, tonight's rows | 4.34% | 3.88% | 3.96 to 3.97% |

Weight error, turn control, speed and size stay the same. With 20 points the unseen halves miss 0.1 points less, and coding
misses 0.2 points more. Both halves go into the final lists, so these rows are no longer a neutral set.

**The coding limit** counts the v4 rows and tonight's rows alike: `03u4n` was chosen on the first set, the new lists on
the second.

**The turn weight is 0.3.** The highest one that the limit allows costs coding, and recent private chats even more. Only a clear
result of `raises` changes it.

**VQ4B7 (65 bytes) is not in Wednesday's lists.** At the same speed as B it is 2% better on coding (weight error plus 1.6
times the missed share) and level on turn control, with 3 points less of turn control at 3 bits. With error feedback of its own
it would be about 4% and 2% better, if feedback helps it as much as VQ4B6. It is the first candidate for the next pack.

## 4e. The final lists (2026-12-22, 01:52)

Built from all collections (main, News, turn starts) at commit `8e8978e81`:

    STAY=0 ERRORS='{"vq4b6":[0.086,0.115]}' ./build_final.sh .../c4x-20261221/final-1

The error pair is the measured VQ4B6 output error, with error feedback on gate/up only. SHA-256 of the lists: A `252cb078…a3c1`,
B `1b4f9eff…6213`, `bm` (B at turn weight 0.45) `094701b8…9678`, importance `aff7be2d…a169`. The lists are also in
`out/tmp-vw/c4x/lists/`: `a.json`, `b.json` and `b-turn-0.45.json`.

| Calculated | `03u4n` | A | B | `bm` |
|---|---:|---:|---:|---:|
| Decode speed, 1 / 4 requests, server with the faster 5090 kernels | 0 / 0 | -4.2 / -2.3% | -0.9 / +2.9% | -1.0 / +2.8% |
| Coding missed (v4 and tonight's rows, mean) | 4.34% | 4.31% | 4.06% | 4.23% |
| recent private chats missed | 4.87% | 4.84% | 4.66% | 4.82% |
| News missed | 27.1% | 10.4% | 9.8% | 10.2% |
| Coding weight error | 0.135 | 0.101 | 0.062 | 0.062 |
| Turn control at 3 bits or better: other tool use / thinking-off decompiling | 7.9 / 7.6% | 58.9 / 61.5% | 57.6 / 60.2% | 62.2 / 65.7% |
| Turn starts at 3 bits or better | 11.1% | 80.4% | 79.3% | 83.8% |
| Experts kept / both planes at 3 bits | 9,358 / 0 | 9,390 / 700 | 9,517 / 795 | 9,468 / 844 |
| Experts in a worse codec than today | 0 | 2,158 | 0 | 0 |

- **News changed the lists.** `03u4n` misses 27% of what News uses, on both halves of its stories. The drafts had no News
  rows. Keeping its experts costs 3-bit experts and some coding.
- **A misses about as much as `03u4n`** on coding and on recent private chats. Its gain there is precision.
- **The faster 5090 kernels change nothing** (`cost-faster.json`): most layers wait for the R9700s. B comes out the same, and A
  would trade 1,265 planes for no gain.
- **Memory alone limits B; speed and memory limit A.** With 1 GB more, B at turn weight 0.45 would have 63 / 67% turn control
  and miss 4.04% on coding. A cannot have two thirds turn control within the coding limit.
- **Lists for more memory** are ready, both at turn weight 0.45: `lists/b-turn-0.45-plus-0.5gb.json` (82.70 GB, 4.13% coding missed,
  40 planes that neither B nor `bm` has) and `lists/b-turn-0.45-plus-1gb.json` (83.20 GB, 4.04%, 90 planes).

## 4g. How the second coding panel is read (2026-12-22, 03:02, before any of its scores)

The panel has 8 sessions with 3 different prompts (5, 2 and 1 sessions). The coordinator fixed this reading:

- **Units:** the 5 sessions of the first panel and the 3 prompts of the second, 8 units of equal weight. Within a prompt the sessions
  are averaged first. The mean has a 90% t interval over units. The old five and the new three are also shown separately, and
  the row-weighted mean beside them.
- **VQ4B6 downs stay only if** the mean gain of `vq4-down` over the 8 units is at least +0.001 KL and the row-weighted mean is not
  negative (rule of 03:09, before any score of the panel; it replaces the one of 03:02, which drew the line at zero). Otherwise, also
  if the two means have different signs, the spare list `bm-plus-1gb-downs` is used. By calculation it costs about 0.001 KL even
  if VQ4B6 downs are as good as their weight error says.
- **News or an error that was found** can explain a loss, but does not decide on its own.
- **Limits:** early turns only. `03u4n` wrote seven of the replies, which favours `packed`. These sessions are not unseen: today's lists
  used seven of them.
- The first panel is also shown without sessions 0020 and 0026, which overlap with the fitted text.

**The old five units come from the v4 holdout** (first coding panel). Values without it and the effect on decisions: section 4l.

**Result (2026-12-22, 03:35): VQ4B6 downs are dropped,** and `lists/spare/bm-plus-1gb-downs.json` is used. Gain over `packed` in KL, with
90% t intervals over units:

| Arm | 8 units | Row-weighted | Old five | New three |
|---|---:|---:|---:|---:|
| `vq4-down` | -0.0035 (-0.0071 to +0.0001) | -0.0040 | -0.0041 | -0.0024 |
| `vq4-gate_up` | +0.0037 (-0.0040 to +0.0115) | +0.0031 | +0.0073 | -0.0022 |
| `vq4f` | +0.0063 (+0.0018 to +0.0108) | +0.0057 | +0.0057 | +0.0074 |

- **It stays negative** without session 0081 (-0.0027), without 0026 (-0.0038) and without both (-0.0029). 0081 is in the fitted
  corpus, and 0026 shares 64 scored rows with it.
- **News** (9 stories, 1,152 rows): `vq4-down` -0.0114 (-0.0261 to +0.0033), `vq4f` +0.0059 (-0.0057 to +0.0174).
- **Gate and up with error feedback show no loss, and no proven gain on their own.** `vq4f` gained here, but less in a second run. The
  combination in use, with IQ1_M downs beside them, is tested in 4i.
- **Which list:** B with 1 GB more needs the server test `margin`, which fills both R9700s to the limit. If that fails, `b-downs` takes its
  place. `bm-downs` stays a spare: at the smaller size it has more turn control, but misses 4.28% on coding and 4.88% on recent private chats.
- **`margin` passed (05:14), so B with 1 GB more stays first.** The list needs 83,197,935,616 bytes. Each R9700 takes 32,852,784,896 with the
  128 MiB margin, and the 5090 took 17,607,407,196 with the synthetic pack: 83,312,976,988 in all, 115 MB more than needed. With the packer's
  5090 limit of 17,592,673,884 it is 100 MB. Each card can leave a gap smaller than one record (at most 18.8 MB), so at most 56 MB is lost.
  If the 5090 gets more than about 44 MB less in the real pack, this no longer holds for certain, so its own start decides on Tuesday evening.
  With 262,144 tokens of context, the v9k server left the 5090 17,607,149,148 bytes, almost the same. `b-downs` has 1.1 GB to spare.
- **Noise:** `packed-again` differs from `packed` by -0.0005 on average, by up to 0.0066 in one session and 1.1 in one row. Only 128
  of 1,024 rows are equal.

## 4f. Changes after the review, and the test on unseen sessions (2026-12-22)

- **A** is `final-2` (`lists/a.json`, SHA-256 `32f1921e...`), built with a limit of 2.5% in the old speed model. The R9700s need time to
  start each format, which that model leaves out.
- **Spare lists without VQ4B6 downs** are in `lists/spare/` (`spare.py`). They are used if the coding test speaks against
  VQ4B6 downs (4g).
- **Missed shares of the lists come from rows used for choosing them.** Fitted on one half of the tasks and read on the other, B misses
  4.57% on coding, A 4.85%, `03u4n` 4.34%. That test favours `03u4n`, which was chosen on both halves.

**The test on unseen sessions**, 25 recent coding sessions of the owner that no list used (first 10,400 tokens; stretches of 24
tokens that also occur in the fitted text are not counted in the verdict; they have classes of their own, and
`unseen.py --all` shows the share over all rows). The reading was fixed before the collection ran:

- Missed share and weight error of `03u4n`, A, B, B with 1 GB more, and the spares of the last two, with a 90% t interval of the paired
  difference to `03u4n` over 8 groups of sessions (`unseen.py`).
- **"Clearly worse on coding":** the whole interval of the difference in missed share lies above zero.
- Beside it stands what the difference is worth in KL, 0.0025 for each point missed, and the part of the weight error, 0.247 for each
  unit. Both numbers come from the coding part of the dose test. For VQ4B6 downs the weight error is no safe guide.
- The test can only show large losses: the interval is about 0.35 points to each side. It is reported with the result.
- The v4 holdout is not measured here. It stays locked.

**Result (05:08): no list is clearly worse; all miss slightly less than `03u4n`.** 25 sessions in 8 groups, 260,000 rows, all layers complete.

| List | Missed | Difference to `03u4n`, points | Groups with more missed | Weight error | KL from missing | KL from weight error |
|---|---:|---:|---:|---:|---:|---:|
| `03u4n` | 4.32% | | | .134 | | |
| `spare/bm-plus-1gb-downs` | 4.09% | -0.23 (-0.35 to -0.12) | 1 of 8 | .069 | -0.0006 | -0.016 |
| `spare/b-downs` | 4.14% | -0.18 (-0.28 to -0.08) | 1 of 8 | .070 | -0.0004 | -0.016 |
| `a` (`final-2`) | 3.99% | -0.33 (-0.40 to -0.27) | 0 of 8 | .108 | -0.0008 | -0.006 |

- Over all rows, with the text that the fit also had, the differences are -0.20, -0.16 and -0.34 points.
- The half-widths are 0.07 to 0.12 points, not the 0.35 expected above, so the test could show smaller losses than planned.
- The KL from the weight error is calculated and not confirmed: it rests on the assumed error of VQ4B6, and gate and up in VQ4B6 showed no
  proven gain on the model (4i).
- All 25 sessions are from 2026-12-21, and `03u4n` wrote their replies, which favours `03u4n` if anything.
- The differences are worth less than 0.001 KL, so coding coverage is no reason to choose between the lists.
- The sessions are new, but come from the same owner and the same kind of work as the fitted ones. Only their first 10,400 tokens are read.
- This is a calculation from the full model's routes. It does not score any list.

## 4i. Two tests of B's combination (2026-12-22, 04:29, before any score)

**1. The mix on the experts of the VQ4B6 test.** `vq4f-gate_up` has the gate and up planes of `vq4f` (954 experts, 731 of them with error
feedback) and leaves every down plane in `03u4n`'s own codec, as B does. It runs beside `packed`, `packed-again` and `vq4f` on the second coding
panel and, if time allows, on the 9 News stories.

- **It supports B** if its mean gain over `packed` on coding is at least 0.001 KL over the 3 prompts, and the row-weighted mean is not
  negative. **It speaks against B** if both means are below zero. Anything else is open.
- The paired difference to `vq4f` is shown with the 8 sessions as units, because 3 prompts give almost no interval.

**Result on coding (04:52): open.** KL gain over `packed`, with 90% t intervals. All scores are finite.

| Arm | Mean of 3 prompts | Mean of 8 sessions | Row-weighted |
|---|---:|---:|---:|
| `packed-again` (noise) | +0.0004 (-0.0008 to +0.0016) | +0.0008 (-0.0017 to +0.0032) | +0.0008 |
| `vq4f-gate_up` | +0.00099 (-0.0016 to +0.0035) | +0.0003 (-0.0043 to +0.0049) | +0.0003 |
| `vq4f` | +0.0036 (-0.0201 to +0.0274) | -0.0023 (-0.0146 to +0.0101) | -0.0023 |

The mean over the prompts is just below the bar of 0.001, and no larger than the noise of `packed-again`. Against `vq4f`, over the 8 sessions,
the gain is +0.0026 (-0.0085 to +0.0137). The test therefore shows neither a gain nor a loss, and the lists stay as they are.

**Repeats differ more than `packed-again` shows.** `vq4f` was scored twice on the same 1,024 rows of the second panel, first on the 5090 and
now on the R9700s. The gain by row has a correlation of only 0.56 between the runs.

| `vq4f` over `packed` | 5090 | R9700s |
|---|---:|---:|
| Row-weighted, second panel | +0.0057 | -0.0023 |
| Prompt pi1 | +0.0037 | -0.0068 |
| Prompt pi2 | +0.0085 | -0.0020 |
| Prompt v4a | +0.0102 | +0.0197 |
| 8 units of 4g, with this run as the second panel | +0.0063 (+0.0018 to +0.0108) | +0.0049 (-0.0018 to +0.0116) |

The mean of both runs gives +0.0056 (+0.0004 to +0.0109). `packed-again` compares two equal arms inside one run, on one card, and so
understates the noise. Differences below about 0.005 on this panel are not reliable from one run.

**Second run of the coding part, on the 5090** (written 05:27, after the first run was read and before any score of the second). Each row counts
with the mean of its two gains; prompts, sessions and the row-weighted mean are formed from that. The bars above stay as they are, and
both runs are also shown alone. The first run's result was known when this was decided.

**Result of both runs (05:51): supports B, by the rule, but it is no proof.** Gain over `packed`, 90% t intervals; no value is non-finite.

| Arm | Mean of 3 prompts | Mean of 8 sessions | Row-weighted | Rows, first / second run |
|---|---:|---:|---:|---:|
| `packed-again` (noise) | +0.0005 (-0.0014 to +0.0023) | +0.0010 (-0.0013 to +0.0034) | +0.0010 | +0.0008 / +0.0013 |
| `vq4f-gate_up` | +0.0019 (-0.0055 to +0.0092) | +0.0032 (-0.0036 to +0.0099) | +0.0032 | +0.0003 / +0.0060 |
| `vq4f` | +0.0042 (-0.0065 to +0.0149) | +0.0017 (-0.0096 to +0.0129) | +0.0017 | -0.0023 / +0.0056 |

The second run alone gives `vq4f-gate_up` +0.0027 (-0.0143 to +0.0197) over the prompts. Every interval of both runs together includes zero, and the
new arm is worse in 1 of 3 prompts and 4 of 8 sessions. Against `vq4f` it gains +0.0015 (-0.0055 to +0.0086) over the 8 sessions. The reading
for the owner stays "no measurable loss, no proven gain".

**Result on News (05:56, one run, 9 stories, 1,152 rows): slightly worse than `packed`.** No rule for News was fixed for this test. All values are finite.

| Arm | Gain over `packed`, mean of 9 stories | Worse in |
|---|---:|---:|
| `packed-again` (noise) | +0.0056 (-0.0032 to +0.0143) | 2 of 9 |
| `vq4f-gate_up` | -0.0064 (-0.0107 to -0.0020) | 7 of 9 |
| `vq4f` | -0.0012 (-0.0196 to +0.0171) | 4 of 9 |

- The loss is 2.7% of the KL of `packed` (0.237). It is about as large as the noise of `packed-again`, but consistent over the stories.
- Against `vq4f`: -0.0052 (-0.0221 to +0.0118). `vq4f` itself gave +0.0059 in its first run and -0.0012 in this one.
- The arm keeps `03u4n`'s experts. It shows what the format costs News, not what B's better coverage of News (10% missed against 27%) brings.
  Only the real list has both.

**2. The real list** `bm-plus-1gb-downs` with its encoded planes, against `packed`, on both coding panels and the 9 News stories.

- **Units** as in 4g: the 5 sessions of the first panel and the 3 prompts of the second, with a 90% t interval.
- **Clearly worse on coding:** the whole interval of the gain lies below zero. **Clearly better:** it lies above zero. Otherwise "no clear
  difference", with the mean and the interval.
- **News** (05:56, before any score of the real list): the same 9 stories, the gain over `packed` paired by story, 90% t interval. **Better** or **worse**
  only if the whole interval is on one side of zero; otherwise "no clear difference". It does not change the reading of coding.
- **Noise:** `packed-again` runs beside the real list on News and on the second coding panel, and is read in the same way. The first
  panel has no such arm, to save time.
- **Order:** the R9700s score News first, then the second coding panel; the 5090 scores the first panel.
- **A repeat of News on the 5090** runs only if there is time. Each story then counts with the mean of both runs, and each run is also shown alone.
- The first panel is also shown without sessions 0020 and 0026.
- If a panel is scored more than once, all complete runs count: the gain of a unit is the mean of its runs. Each run is also shown alone.

**More runs of the real list** (written 06:20, before any score of the real list was read). They run whatever the first runs show.

- **Both coding panels once more,** on the 5090. Every unit counts with the mean of its complete runs, and each run is also shown alone. A run
  counts as complete if it ended with exit 0 and has every row.
- **Turn starts with thinking off** (`start` and `start2`, 8 first turns of decompiling), on the R9700s. Measure: the log-odds that the turn opens
  with prose, as in `readout.py`, for the real list minus `packed`, paired over the 8 prompts, 90% t interval.
  - **Clearly better:** the whole interval lies below zero (less prose). **Clearly worse:** it lies above zero. Otherwise "no clear difference".
  - Shown beside it: the difference to `full`, the KL to `full`, and in how many prompts the likeliest first token is the one of `full`.
  - The prompts are all of one kind and from one project. The result does not carry over to other work with thinking off.
  - None of the 8 prompts is in a text that a list was fitted to. But the scores of the 4 `start` prompts helped choose the recipe of the
    lists (4a). The 4 of `start2` were never scored, so their mean is also shown alone. If it points the other way, the result is called open.
  - **With `start2` alone** (07:21, before its score; `start` moved to Tuesday night): 4 prompts can show a direction, but never "clearly better" or
    "clearly worse", however large the difference is. The direction is **"less prose"** if all 4 prompts have a lower log-odds than `packed`, **"more
    prose"** if all 4 have a higher one, and otherwise "no direction". The interval is shown but decides nothing. The owner's page calls the
    question open and names the direction. The verdict over all 8 prompts follows on Tuesday night.

### Results of the real list

**News (06:47, first run): better.** 9 held-out stories, 1,152 rows, exit 0, all values finite.

| Arm | Gain over `packed` (90% t interval) | Worse in | KL to `full` |
|---|---:|---:|---:|
| `packed` | | | 0.240 |
| `packed-again` (noise) | -0.0008 (-0.0100 to +0.0084) | 5 of 9 | 0.241 |
| real list | **+0.1209** (+0.0409 to +0.2009) | 1 of 9 | 0.119 |

The one story that is worse loses 0.014 and is close to the full model in both (0.008 and 0.022). The gain is about 19 times the loss that
the format alone showed in the test above. No story is in the fitted text, but the lists were fitted to requests of the same kinds.

**The first panel comes from the v4 holdout** (first coding panel). Values without it and the effect on decisions: section 4l.

**Coding, first reading (06:54, first panel, first run on the 5090).** 5 sessions, 640 rows, exit 0, all values finite. The verdict needs the 8 units
of both panels.

| Rows | Gain over `packed` (90% t interval) | Worse in |
|---|---:|---:|
| 5 sessions | +0.0216 (+0.0051 to +0.0381) | 0 of 5 |
| Without 0020 and 0026 | +0.0296 (+0.0015 to +0.0576) | 0 of 3 |

The KL to `full` falls from 0.061 to 0.039. The gain is 5 to 10 times what `vq4f` and `packed-again` moved between runs.

**Coding, second reading (07:12, one run of each panel):** clearly better so far, before the repeats on the 5090. The final result is below.

| Rows | Gain over `packed` (90% t interval) | Worse in | Row-weighted |
|---|---:|---:|---:|
| **8 units of both panels** | **+0.0228** (+0.0125 to +0.0331) | 0 of 8 | +0.0193 |
| Without 0020 and 0026 | +0.0272 (+0.0153 to +0.0390) | 0 of 6 | |
| Second panel alone, 3 prompts, on the R9700s | +0.0247 (-0.0005 to +0.0500) | 0 of 3 | +0.0179 |
| `packed-again`, second panel, 3 prompts | -0.0029 (-0.0054 to -0.0003) | 3 of 3 | -0.0031 |

`packed-again` is the same pack as `packed`, yet its interval leaves out zero. Intervals over the 3 prompts alone are therefore not reliable. The gain
of the real list is about 6 to 8 times as large.

**Coding, final (08:02): clearly better.** Both panels ran twice; all four runs ended with exit 0, with every row and only finite values.

| Rows | Gain over `packed` (90% t interval) | Worse in | Row-weighted |
|---|---:|---:|---:|
| **8 units, each the mean of its runs** | **+0.0229** (+0.0130 to +0.0329) | 0 of 8 | +0.0190 |
| Without 0020 and 0026 | +0.0276 (+0.0168 to +0.0385) | 0 of 6 | |
| First panel, run 1 / run 2 (both 5090) | +0.0216 (+0.0051 to +0.0381) / +0.0229 (+0.0078 to +0.0380) | 0 of 5 / 0 of 5 | +0.0216 / +0.0229 |
| Second panel, R9700s / 5090 | +0.0247 (-0.0005 to +0.0500) / +0.0234 (-0.0029 to +0.0497) | 0 of 3 / 0 of 3 | +0.0179 / +0.0161 |

- The KL to `full` falls from 0.063 to 0.044 over all rows, by 30%. All 13 sessions favour the real list on average.
- `packed-again` on the second panel: -0.0017 (-0.0035 to +0.0001) over both runs.
- The first panel never ran on the R9700s.
- "All 13 sessions" holds for the mean of both runs. In the second panel's run on the R9700s, session 0077 was worse by 0.0019.
- **The first panel comes from the v4 holdout** (found at 11:41). Its five sessions are the starts of holdout files 0006, 0012, 0020, 0026 and 0027. The panel was built on Monday
  evening as "score only", before the holdout was locked at 02:52 on Tuesday. The dose test, the plane test and the VQ4B6 test had used it by then or were running. After the
  lock it was still used for the readings of 4g and for both runs of the real list. That was a mistake: these scores helped choose between the first pack and `03u4n`, and
  the owner had not been asked. Nothing was fitted to the holdout. The owner has declared these five sessions spent. All 54 had already been scored on 2026-12-18 (4l).
- **Without the first panel,** the real list gains +0.0170 (+0.0077 to +0.0263) over the 8 sessions of the second panel, mean of both runs, worse in 0 of 8. Over its 3 prompts it is +0.0241
  (-0.0017 to +0.0498). That panel is in the text that the lists were fitted to, so no clean coding score of the real list exists yet.
- **Overlap with the fitted text** (checked at 08:22, after the scores were read, at the reviewer's request): the whole second panel is in it. So are
  135 of the 640 scored rows of the first panel, by stretches of 24 tokens. On the other 505 rows the gain is **+0.0231** (+0.0044 to +0.0418) over the 5
  sessions, worse in 0 of 5; the two runs alone give +0.0230 and +0.0232. The overlap therefore does not explain the gain.

**Turn starts, `start2` (07:45): direction "less prose", no verdict yet.** 4 prompts that were never scored before, exit 0, all values finite. `start` is running;
the verdict comes from all 8 prompts.

| Mean of 4 prompts | `full` | `packed` | Real list |
|---|---:|---:|---:|
| Log-odds of prose | -2.26 | +3.00 | -2.35 |
| Probability that the turn opens with a tool call | 88 to 91% | 1 to 26% | 86 to 95% |
| Likeliest first token is the one of `full` | | 0 of 4 | 4 of 4 |
| KL to `full` | | 2.51 | 0.02 |

The difference in log-odds is -5.35 (-6.86 to -3.83), lower in 4 of 4.

**Turn starts, all 8 prompts (08:17): clearly better.** `start` also ended with exit 0, and all values are finite.

| | `full` | `packed` | Real list |
|---|---:|---:|---:|
| Log-odds of prose, mean of 8 | -2.22 | +3.52 | -2.54 |
| Probability that the turn opens with a tool call | 82 to 96% | 0.1 to 28% | 86 to 98% |
| Likeliest first token is the one of `full` | | 0 of 8 | 8 of 8 |
| KL to `full` | | 2.90 | 0.02 |

The difference in log-odds is **-6.06** (-7.38 to -4.75), lower in 8 of 8. `start2` alone, never scored before: -5.35, 4 of 4. `start` alone: -6.78, 4 of 4.
Only the first token of a turn is scored, in one kind of task from one project.

## 4h. For the next pack: a factor on down weights (2026-12-22, 03:48, before any score)

The outputs of `03u4n`'s experts seem too short, by about 11% in the first fits. A factor on each expert's down weights can correct that. The
test arms are `packed`, `packed-again`, `down-length-1` (full length), `down-least-error` and, if time allows, `down-length-half`.

- **Changed at 11:41, before any score:** the first coding panel is from the v4 holdout and is not used any more. Five other recent sessions of the owner take its place
  (`private/c4x-20261221/more-chats`): those outside the 12 whose 128th new reply row comes first (0007, 0019, 0012, 0018, 0013). None of their scored rows is in holdout
  text. "First panel" below means these five.
- **Rows:** the first coding panel (5 sessions) and 12 recent sessions of the owner that no list or fit used, 128 rows each
  (`private/c4x-20261221/down-scale`).
- **Units:** ten of the twelve share one system prompt but have different tasks. Tonight the sessions of one prompt differed from each
  other as much as the prompts did. So each of the 17 sessions is a unit.
- **An arm counts as better** if its mean gain over `packed` is at least 0.001 KL, the 90% t interval over the 17 sessions lies above zero, and
  the mean over the 8 prompts (sessions averaged within a prompt first) is also positive. Anything else is "not shown".
- **Noise:** `packed-again` is read the same way and shown beside every arm. If time allows, so is `down-one`, with all factors at 1.
  If its mean is more than 0.002 KL from zero and its interval leaves out zero, the program is checked before any arm is read.

**Ready for Tuesday night (07:37, before any score).** The factors cover 1,717 experts (SHA-256 `3dfb7bdf...` of `factors.json`, private); 18 of them have too
few rows and keep 1. The program is `80909765a`, reviewed with GO. Run it in its own worktree, `deepseek-1214-down-scale`:

    C4X_ROOT=.../c4x-20261221/more-chats ARMS=down-scale ./run.sh --5090 coding   # the 5 sessions of more-chats, 60 to 80 min
    C4X_ROOT=.../c4x-20261221/down-scale ARMS=down-scale ./run.sh coding         # 12 recent sessions, R9700s, 40 to 55 min

- **Overlap with the fit:** none of the scored rows of the 12 sessions, 0006, 0012, 0020 and 0026 is in it; 0027 shares 4 of 128 rows. Some prompts share
  text with fit sessions, mostly text that many sessions have. 0006 shares 14% of its prompt with only two, so the result is also shown without 0006.

## 4j. For the next pack: VQ4B6 or IQ1_M for the down planes (2026-12-22, 08:41, before any plane is encoded or scored)

**Why again.** 4g dropped VQ4B6 downs because they showed no gain: -0.0035 (-0.0071 to +0.0001) on coding and -0.0114 (-0.0261 to +0.0033) on News, one run,
inside `03u4n`. Later runs showed that one run moves by about as much. In every expert checked, VQ4B6 has the lower weight error (.115 against
.182). So the question is open. Wednesday's lists do not change.

**Arms:** `iq1m`, the first pack's list; `vq`, the same list with VQ4B6 in all its 6,627 IQ1_M downs (`private/.../down-format/list.json`, SHA-256 `bd563b54...`);
`iq1m-again`, the first list once more, for the noise. `full` and `packed` run as always. More planes change than in 4g, but they carry about the same share of coding
(44%), so no larger effect is to be expected there. On News they carry 54% of the use, against 22% in 4g, so a larger effect is possible. The gain calculated from the weight error is about +0.0025 KL on coding and +0.003 on News.

**Units and measures.** The gain is KL(`iq1m`) minus KL(`vq`), paired by row; positive favours VQ4B6. 90% t intervals.

- **Coding, 20 units** (changed at 11:41, before any score, because the first panel is from the v4 holdout): the 3 prompts of the second panel and 17 recent sessions of the owner that
  no list was chosen on (the 12 of the panel of 4h and the 5 of `more-chats`). The 17 are also shown alone.
- **News, 9 stories. Turn starts, 8 prompts,** as log-odds of prose. **Other work with thinking off, 10 tasks** (unit `off`): it had no weight in the choice of experts, so it is
  the one other kind of text that was not used for choosing. It is shown and decides nothing.

**Reading** (final at 08:47, after the review and with the coordinator's agreement, before any plane is encoded or scored)

| Coding, 20 units | Then |
|---|---|
| **Better:** the whole interval lies above zero | VQ4B6, unless News or turn starts are clearly worse. Then the owner decides. |
| **Worse:** the whole interval lies below zero | IQ1_M |
| **Equal:** the interval contains zero and its lower end is at or above -0.005 | The lower weight error decides: VQ4B6, unless News or turn starts are clearly worse. Then IQ1_M. |
| **Open:** the interval contains zero and its lower end is below -0.005 | A second run. If it is still open, IQ1_M stays, because it is the tested one. |

- **A second run of all coding panels** follows if the reading is open, and also if the mean of the first run lies within -0.005 and +0.005: "better" and "worse" then count
  as open. It runs on the other card type if possible. The mean of both runs is then read with the same table, and that reading is final. By the
  reviewer's simulation, one run gives "better" or "worse" by chance in about half of all cases if runs differ by 0.0025.
- **"Equal" can accept a true loss of up to about 0.003 KL.** That is intended, because the lower error then decides. It is an eighth of what the first pack gained on
  coding, and about the size of the loss in 4g.
- **Clearly worse** on News or turn starts: the whole interval lies on the bad side of zero. News is a weak veto with 9 stories: the -0.0114 of 4g did not count as clearly
  worse. The results of 4g are shown beside the new ones.
- **Noise:** `iq1m-again` is read like `vq`. If its mean on coding is at least as far from zero as that of `vq`, "better" and "worse" count as open. It shows only the
  noise inside a run, not between runs.
- **Turn starts need all 8 prompts** (added 08:48, before any score). The format is decided only when both `start2` and `start` are in. If `start` does not fit tonight, it runs in
  the next free slot. Until then the result is "coding decided, turn starts open", and 4 prompts show a direction only, as in 4i.
- **If time is short,** `off` is left out first, then `start` moves to the next slot. Time for the second run is planned from the start.

**The size is not equal.** VQ4B6 needs 332,516,352 bytes more for these planes, and the first pack leaves only about 100 MB free. The test leaves that out. There are two
ways to pay for it (calculated, 08:44):

| | Experts | Coding missed | Recent private chats missed | News missed | 25 unseen sessions |
|---|---:|---:|---:|---:|---:|
| First pack | 9,543 | 4.08% | 4.70% | 9.91% | 4.09% |
| VQ4B6 downs, 29 experts dropped, no space left | 9,514 | +0.06 | +0.06 | +0.10 | +0.05 |
| VQ4B6 downs, 42 experts dropped, size of the first pack | 9,501 | +0.08 | +0.08 | +0.15 | +0.06 |
| VQ4B6 also in place of IQ2_XXS downs, the list of 01:50 with 1 GB more | 9,574 | -0.06 | -0.05 | -0.12 | -0.05 |

- **Dropping experts** costs at most 0.0002 KL on coding by the fit of 0.0025 for each point, about 4% of the limit for "equal". The experts are those with the least harm for each byte by the lists' own
  objective.
- **No expert has to go.** A VQ4B6 down is 410,624 bytes smaller than an IQ2_XXS down, at an error of .115 against .110. Changing 810 of the 1,521 IQ2_XXS downs,
  four of the layers that use them, pays for all of it. This test does not cover that change.

**Second step, if there is time:** both versions with their downs corrected to full length, each with factors fitted to its own planes. It compares four arms in
one run with the program of 4h, and gets its own rule before its scores.

## 4k. The clean coding test of B (2026-12-22, 11:49, before any score)

The list `real` (B with 1 GB more, as in 4i) against `packed` (`03u4n`) on 17 recent sessions of the owner, 128 scored rows each. It runs right after
the gate of B's pack.

- **Units:** each of the 17 sessions. The gain is the KL of `packed` minus that of `real`, with a 90% t interval over the 17 (t = 1.746).
- **Clearly worse:** the whole interval lies below zero. **Clearly better:** the whole interval lies above zero.
- **Not shown:** the interval contains zero. The report then gives the size of the mean gain and the interval, and says neither "equal" nor "no harm".
- **What follows:** "clearly worse" means that B is no longer recommended for Wednesday because of this test, and the owner decides with the numbers. In the other two
  cases the recommendation stays, and the page gets the result as it is.
- **Shown beside it, without a verdict:** the mean over the 8 prompts, the number of sessions that are worse, and the 12 sessions without those that share much text (below).
- One run on each set of sessions. If a set is repeated, a session counts with the mean of its complete runs.

**How clean the 17 are** (checked at 11:45 by stretches of 24 tokens and by common starts, against all 278 sessions of the main collection, 188 of
News, 10 of turn starts, 7 of thinking-off decompiling and the 192 calibration sessions of `03u4n`):

| Used for | The 17 sessions themselves | Text that they share with sessions that were used |
|---|---|---|
| Choice of experts and codecs, use counts in the lists | no | yes, see below |
| Importance values | no | yes, the same collections |
| Error feedback of VQ4B6 (`stats-1`, 15 sessions) | no | only common text; none of its sessions is from this group |
| Down factors and later captures | no | up to 4 sessions of the same day |
| Calibration of `03u4n` | no | system prompts and other common text |
| A count of expert use, 05:08 | **yes, all 17** (among 25) | |

- **No scored row** of the 2,176 ends in a stretch that is in any of these texts, and none of the 17 is a session that was used.
- **The count at 05:08** read which experts these sessions use. It came after the lists were final (02:49) and changed no list. By its missed share alone, A was best
  (3.99% against 4.09% for B), and B stayed first. It was named on the page as support for B. So the 17 are unseen by the lists, but their expert use is known.
- **They are not a different kind of work.** Ten other sessions of the same owner from the same days, with 10 of coding's 60 points, helped choose the lists. The 17 were left out
  only because of a limit on rows.
- **Shared text before the scored rows:** after the first 2,048 tokens, 12% to 92% of a session is also in the fitted text, mostly in one or two of those ten sessions. It is more than half in
  five: 0013 (92%), 0018 (78%), 0006 (74%), 0012 (68%) and 0014 (59%). The result is therefore also given **without these five**, for 12 sessions (t = 1.796).
- **The replies were written by `03u4n`,** which favours `packed`.

## 4l. Results that used the locked holdout (2026-12-22, 11:49)

The first coding panel (`code-0006`, `-0012`, `-0020`, `-0026`, `-0027`) consists of starts of v4 holdout sessions. Five runs scored it. Each run folder has a note,
`HOLDOUT-PANEL.txt`. Gains are in KL over `packed`, with 90% t intervals.

| Test | With the first panel | Without it | Decision, and what it would have been |
|---|---|---|---|
| Dose (4c) | `book-1000` +0.0138, `book-2000` +0.0157, `book-4000` +0.0123, `drop-2000` -0.0030 | no coding value | The removal price stays at 1.6. **Same:** 1.6 was the default, and the test could only have lowered it. |
| Planes (4b) | `gate_up-1500` +0.0180, `down-3000` +0.0066 | no coding value | The lists stay. **Same:** without a result, the factor stays 1. |
| VQ4B6 on gate, up and down, `vq4` (4c) | +0.0033 (-0.0049 to +0.0116) | no coding value | "Open", B stays a candidate. **Same:** without a result it is also open. |
| VQ4B6 downs, `vq4-down` (4g) | -0.0035 (-0.0071 to +0.0001), 8 units | -0.0024 (-0.0134 to +0.0086), 3 prompts; -0.0039 (-0.0127 to +0.0049), 8 sessions | Downs dropped. **Same:** the bar was +0.001. |
| VQ4B6 on gate and up, `vq4-gate_up` (4g) | +0.0037 (-0.0040 to +0.0115), 8 units | -0.0022 (-0.0219 to +0.0175), 3 prompts; +0.0006 (-0.0068 to +0.0080), 8 sessions | Kept. **Same, with less support:** no loss is shown, and no gain. |
| The same with feedback, and downs, `vq4f` (4g) | +0.0063 (+0.0018 to +0.0108), 8 units | +0.0074 (+0.0017 to +0.0132), 3 prompts; +0.0057 (-0.0009 to +0.0122), 8 sessions; in two later runs together +0.0042 (-0.0065 to +0.0149) and +0.0017 (-0.0096 to +0.0129) | No rule rested on it. |
| Real list, B (4i) | +0.0229 (+0.0130 to +0.0329), 8 units: "clearly better" | +0.0241 (-0.0017 to +0.0498), 3 prompts; +0.0170 (+0.0077 to +0.0263), 8 sessions, worse in none | B recommended. **Same recommendation, but the coding verdict falls.** |

- **Choice of B.** The lists and their order were fixed by calculation at 02:49 and rest on routes from the fitted text, not on this panel. Without the first panel, B is still clearly better on
  News and on turn starts, and nothing points to harm on coding. But by the rule of 4i, with the 3 prompts as units, coding would read **"no clear difference"** and not "clearly better".
  Over the 8 sessions the gain is clear, but that unit was not the rule, and all 8 are in the fitted text. Section 4k gives the clean answer.
- **VQ4B6 for gate and up,** two of the three planes of an expert. The gate-only test of 4i never used the first panel. It gives +0.0019 (-0.0055 to +0.0092) over the 3 prompts
  and "supports B" by its rule, without proof. The plan to use VQ4B6 there would not have changed.
- **What does fall away:** the gate factor of 2.4 for the next pack, and the conversion of errors into KL (0.247 per unit of weight error, 0.0025 per point missed). Both were
  fitted to this panel only. They must be measured again on other sessions before a list or a rule uses them. In 4h to 4j they served only to say what size of effect to expect.
- **Not affected:** News, turn starts, the count on unseen sessions, the gate-only test, and all calculated values of the lists.
- **The programs refuse such panels** (`news-score/holdout.py`). Tonight's runs use its first version, which knows only exact copies and equal starts. The version after it reads a list of locked
  sets, stored as hashes in `private/locked-sets`, and also refuses 256 tokens in a row of locked text anywhere in a sequence. `c3fwd.py` (and so `forward.py`), `collect.py`, `run.sh` and `gpu.sh` call it.
  Eight holdout sessions (0002, 0008, 0011, 0026, 0028, 0030, 0032, 0034) have no 256 tokens of their own in a row, so they are only found by an exact copy or an equal start.
  `holdout.py lock` stops if a session has neither a start nor text of its own, and the check stops if a set's file is missing from the list. **Not covered:** copies of the programs in other worktrees, older
  programs that read sessions themselves (`stage1_kl.py`, `max_screen.py`, `max_quality_readouts.py`, `attr/`), and anything sent to a server. `inputs.py` no longer reads the v4 evaluation folder.
  Because of session 0083, `collect.py` no longer accepts the main collection. A new collection must be built without it. The owner has declared the five spent (11:46). The other 49 stay locked.

**The other 49 were not untouched either** (found at 11:53, from the scored rows of every run on record). On 2026-12-18, before they were locked, three runs of the reference program scored **all 54 sessions** with the
full model, `cal1` and candidate expert lists, in `corrected-calib-1214-v4/v4-candidates`:

| Run | Finished | Sessions | Scored rows |
|---|---|---|---:|
| `work-main` | 12-18 07:44 | 41 of 41: 0000 to 0039 and 0053 | 42,471 |
| `decomp-main` | 12-18 08:56 | 13 of 13: 0040 to 0052, so also 0042 and 0050 | 6,837 |
| `work-halves` | 12-18 18:39 | the same 41 | 42,471 |

- **What they were used for:** choosing how many experts a pack keeps. The largest list, `S-fill`, lost 60% less on work than `cal1` and 79% less on decompiling. That evening
  the owner asked for the largest size, and `03u4n` descends from that list. The lists themselves were built from calibration counts, not from these scores.
- **What this means for B against `03u4n`:** the 49 did not help choose B's changes, but they helped choose the base that both packs share. None of the 54 sessions was itself
  used to fit anything. But one private coding chat of the fitted text (`0083` of the main collection) shares a stretch of 2,333 tokens with holdout session 0023, nearly all of it
  context. That is 18% of session 0023. A test with it must leave it out. They can still serve as a test that B's choices have not seen, but not as an untouched one.
- **`dec-0042` and `dec-0050`** are starts of holdout sessions 0042 and 0050. They were in the first panel's folder and its copies, for the unit `turns`, which was planned but never ran. Since Monday no run
  has scored them, and nothing in this plan or on the owner's page rests on them.
- **All scores since Monday** were checked by the sequences in the score files, 34 files in `c4x-20261221` and `c4pack-20261221`. Only the five runs above scored holdout sessions, and only these five sessions.
  `c4pack-20261221/readout-test` holds copies of the dose scores under other names. Attempts that ended early left no score files.
- **Copies:** 19 holdout sessions are in `c4x-20261221/unseen`, which was never collected or scored. Older corpora (`corrected-calib-1214` to `-v3`) hold 48 to 54 of the same files as their evaluation part. What
  was scored from those before 2026-12-18 was not traced one by one.

## 4m. Text that our own pack wrote: may it help choose experts? (2026-12-22, 12:25, before any count)

For the pack after Wednesday. A further set of private replies (`extra_review`) is counted as context, with weight 0.025 taken from coding. The replies of its DeepSeek run were written by `03u4n`. They get a class
of their own, `reply_pack`, with weight 0. Two questions decide whether that may change. The full model computes the expert use in all cases; only the text differs.

- **What is compared:** layers 20 to 39, where only replies run in serving. The main collection keeps the replies of the full model on private coding tasks only mixed with those of ValCraft. So
  `reply_source.py` counts them again, apart (`private/c4x-20261221/reply-source`, 363,462 tokens, about 18 min on the 5090). None of its classes can enter a list or the importance.
- **Units:** eight of the full model (19,707 reply rows) and eight of `03u4n`: six from nine recent private coding chats (10,356 rows) and the two halves of the review (about 9,700 rows).
- **How different (question 1):** the shift between the two groups, in units of the mean distance between two units of the full model. Sampling noise cancels. The same number for the context shows how
  much comes from other topics.
- **Does it favour `03u4n`'s experts (question 2):** the router share on kept experts, on replies minus on the same units' context. The favour is this difference for `03u4n`'s text minus that for the full
  model's, in points, with a 90% interval over units.

**Rule for the review** (changed at 12:29 after the reviewer's report, before any count). Its replies may count only if all three hold:

1. The shift of the review's two halves **alone** is at most 0.5: they differ from the full model's replies by no more than one of its units typically differs from their mean. Over all eight units together, even a
   very different review would pass, because the other six dilute it.
2. The upper end of the interval of the favour, over all eight units, is at most +0.7 points.
3. For the review's two halves alone, the favour is at most +0.7 points on average. Two units give no useful interval.

If they count, they do so inside the 0.025 that is already fixed, as ordinary reply rows. **Unclear means weight 0:** any point missed, or a collection that is incomplete. No list is built or compared before the
result is written down here.

**Rule for the recent private coding chats.** Their replies, also written by `03u4n`, already count in Wednesday's lists as reply rows of `work`, weight 0.10. Those lists stay. For the next pack, only the favour over
their six units decides (changed at 12:30, before any count):

- **Mean at most +0.7 points:** the replies keep counting.
- **Mean above +0.7, and the lower end of the interval above zero:** `work` counts as context only.
- **Mean above +0.7, but the interval reaches zero:** open. The replies keep counting until the cleaner test below has decided.

These replies count today, so noise must not remove them. With a spread of 1 point between units and no real favour, a limit on the upper end of the interval would have removed them in 68% of cases (the reviewer's simulation).
Their shift is shown beside that of the context, but does not decide. A new topic is the reason to have these sessions.

- **Not fully blind:** Wednesday's lists already used these replies, and it is known that `03u4n` misses 4.87% on these sessions, against 4.34% on coding.
- **Why 0.7:** the comparison hides part of a favour, because `03u4n`'s experts were chosen on these same sessions of the full model. A list of the same size, chosen on one half of coding, misses 1.27 points more on the other
  half than on its own. `03u4n` used both halves, so 1.27 is a rough upper estimate. With it, the true favour would be at most about 2 points, less than half of the 4.8 points that `03u4n` misses there.
- **The mix of reply kinds** alone gives about +0.31 points for the private coding chats and +0.14 for the review (the reviewer's calculation from the full model's coding replies). It makes passing harder.
- **A difference does not prove that the author is the cause.** The groups also differ in topic, length and thinking:

| Median per session | Full model | `03u4n`, 12-21 | `03u4n`, review |
|---|---:|---:|---:|
| Sessions | 36 | 9 | 3 |
| Tokens | 4,414 | 16,000 | 40,613 |
| Counted replies | 1 | 4 | 5 |
| Thinking tokens per reply | 2 | 42 | 94 |

- **Fixed inputs:** `reply_source.py` at `7d448607e` (SHA-256 `c26f71c553c97bea...`), which prints the outcome of every point and stops on an incomplete collection. Manifests: comparison `49f3fa87fa380f5c...`, review `740294f0c03f324e...`. Hash over the
  hashes of all files (`sha256sum manifest.json *.u32 *.u8 | sha256sum`): `80a3462156730195...` and `f2d6d1ddb5070211...`.
- **Other limits:** the review is a single one. Units share some text, so the intervals are a little too narrow. Expert use says nothing about whether a reply is good.

**A cleaner test, not built:** let `03u4n` answer the same prompts that the full model answered in its 36 private coding chats, and count both. Topic, context and length of the conversation are then equal, and only the author differs.

- **Cost:** `03u4n` reads about 200,000 prompt tokens and writes about 20,000 for each round of answers; two rounds are better, because one answer varies by chance. It needs a server with `03u4n` outside production, and then one count of about
  12 min for each round on the 5090. No text leaves this machine. Only the first reply of each session can be compared strictly.
- **What stays:** the bias from `03u4n` having been chosen on the full model's replies.

## 5. Path to Wednesday

| When | Where | Step | Time |
|---|---|---|---|
| Mon 21:18 – Tue about 05:00 | R9700 pair | Precision test | until the production gate; what is left waits |
| Mon about 22:00 – Tue 05:00 | 5090 | Three collections, then the News part of the test | about 4 h, then 1.5 h |
| Tue 05:00 – 08:55 | all | Tonight's production gate | |
| Tue 05:00 – 07:00 | CPU | `merge.py`; ladder with the new data; price from `coding`; review and the owner's OK | about 1 h |
| Tue 07:00 – 14:00 | CPU, beside production | Encode all records, build, check bytes | see below |
| Tue 17:30 – Wed about 05:00 | all | Gates | about 10–12 h; 8–10 h with the short score |
| Wed until 08:55 | | One retry, or the return to `03u4n` | 4–6 h |

**Encoding.** A new importance file means a full re-encode.

| Records | Thread time each | Total | At 16 threads | At 8 |
|---|---:|---:|---:|---:|
| 1,270–3,400 at 3 bits | about 1.5 s | 0.5–1.4 h | minutes | minutes |
| 3,300–7,300 at 1–2 bits | 15–20 s | 14–41 h | 1–2.5 h | 2–5 h |

Add about 12 min for the container and an hour for checks. The 3-bit figure is one timed synthetic plane;
the 2-bit figure is the existing encoder. **The plan uses the existing encoder.** Only if the better one
holds on replies does it replace it, at an estimated 3.5–5 h with 16 threads. Encode in this order, so that a stop
leaves something usable:

1. The 3-bit records, in minutes.
2. Low-bit records in whole layers, decoder layers 20–39 first: there the old importance data fits serving least.

A pack may mix both encoders, because the formats do not change. Keep 30 GiB available, and stop if production slows down.

**Gates on Tuesday evening**, in this order:

| Gate | Time | If it does not fit | Risk of the cut |
|---|---:|---|---|
| Kernels of the mixed and 3-bit codecs on both card types | 102–175 min; do the 5090 part tonight if it is ready | Never cut | Wrong output |
| Pack correctness (step 3) | about 57 min | Never cut | A broken pack in production |
| Leaks, broken calls and loops (4b), then judging | about 30 min plus judging | Fewer contexts | Rare loops stay unseen |
| Turn starts, thinking off, and the known-wrong story, served | about 30 min (estimate) | Turn starts only | News errors found by users |
| Speed at 1–12 requests | about 45 min | 1, 4 and 8 only | Slow at high load; balance may need a second fit |
| **Score the final list** against `03u4n` on tonight's panels, with the hard limit on coding | about 4–5 h on the pair, at tonight's rate | `coding`, `start` and `turns` only, about 2.5 h | A weaker workload is seen by users first |

The last gate replaces the usual KL comparison (4a, 2–4 h): it answers the same question on rows that nothing
was fitted to. It uses the same rule, with the hard limit on coding. The final list is a new pack that no test tonight covers, so do not skip it. All gates in a row
take about 10–12 h with judging. That is too tight for one retry, so start scoring first on the R9700s wherever the
other gates leave them free, or use the short version.

The kernel gate is the critical one. If the 3-bit kernels are not reviewed by Tuesday 17:30, build with the
2-bit codecs only, or stay on `03u4n`.

**Still to do**

- The packer must accept `arms.py final` output (a codec per plane) and `merge.py` importance. Its present
  checks expect whole row counts and one codec per layer. Owners: the codec and 3-bit branches.
- Placement over the three cards. The plan assumes today's split of bytes, and that 3-bit experts may sit
  on any card.
- The middle tier (IQ2_XXS and IQ2_XS by expert) is not part of tonight's test. Only the Tuesday score covers it.
- Scoring the final pack needs the reference to read the new codecs from the pack file.

## 6. Weights and guardrails

**Proposed weights.** The owner approves them together with the expert list on Tuesday:

| Workload | Weight | What the usage shows |
|---|---:|---|
| Coding, thinking on | 60% | Work alone wrote 35% of the output tokens on 2026-12-21 |
| News: bias scoring and summaries | 15% | 539 calls on a normal day, few tokens. Raised because mistakes are visible |
| Decompiling, thinking on | 15% | Part of the 44% from other thinking-on tools |
| Decompiling, thinking off | 10% | Quick first attempts; thinking-off tools wrote 11% of output tokens |

**News at 15% or 25%.** The difference between the two lists cannot be computed before News has router
statistics. After the collection, `arms.py final` for both weights and `arms.py compare` show which experts
change and what each list misses for coding and News. It takes minutes on the CPU.

General chat and other thinking-off tool use have no weight. Within News, request kinds follow their calls per day after
three of every kind.

**Guardrails against `03u4n`:** turn control, leaks, broken calls and loops no worse beyond noise; turn
starts better; the 56 MXFP4 experts unchanged; first-token peaks within the existing gate; the bias
reference set as a final test that nothing was fitted to.

## 7. Decisions for the owner

1. The weights in section 6, on Tuesday, with the expert list for News at 15% and at 25%.
2. If Tuesday evening runs out of time, is the shortened score of the final list enough?
