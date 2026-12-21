# DeepSeek 1214 candidate 4: record-selection draft

**Owner review only.** No approval receipt, encoding, packing, placement approval, or GPU work.
The format and product constraints are in [the mixed-codec plan](deepseek-1214-mixcodec.md).
The seal-relative maps and all record-level results are private; nothing here reproduces private
calibration text or rows.

## Recommendation and budget

Review `pair-map-margin.json` first. It puts the held-out turn-control findings into a real
mixed-IQ selection at the W0 payload budget. The two larger maps are sensitivity arms, not
recommendations to spend that much memory or change production capacity.

W0 (`max-1214-protected-03n`) has **82,385,141,760 active durable routed bytes** across 9,363
records, 223 native. B-with-margin (`03u4n`) has **82,380,349,440 bytes**: the seven drops free
61,470,720 bytes, the two native raises cost 19,077,120 bytes, and the two native restores cost
37,601,280 bytes. Net freed versus W0: **4,792,320 bytes**. The byte totals were independently
reconstructed from the two artifact directories, exact codec sizes, and frozen memberships, then
checked against both `step1/freeze.json` ledgers and B's `step2/swap-receipt.json`. They are not
artifact sizes, placement budgets, or a measurement of free card memory.

The three ceilings are B plus its freed bytes, then that ceiling plus 1 or 3 decimal GB. Every
map is sparse **against W0**, not against B or the previous tier.

| Map | Room above B (bytes) | Selected durable bytes | Delta vs W0 (bytes) | IQ raises | Native restores | Drops |
|---|---:|---:|---:|---:|---:|---:|
| `pair-map-margin.json` | 4,792,320 | 82,384,957,440 | −184,320 | 48 | 2 | 7 |
| `pair-map-plus1gb.json` | 1,004,792,320 | 83,384,985,600 | +999,843,840 | 1,832 | 2 | 7 |
| `pair-map-plus3gb.json` | 3,004,792,320 | 85,385,134,080 | +2,999,992,320 | 3,788 | 2 | 7 |

- **Well-evidenced intervention targets:** the four native single-record W0 interventions in
  `ATTR.md` §2.4 all improved held-out calibration `rows/tc` and `rows/eos`. Joint recovery on the
  held-out half was 0.46 and 0.42, respectively. This did not establish DSML improvement, did not
  transfer to the 50k incident, and says nothing about which projection to change. No new native
  promotion is proposed on a source-only signal.
- **Native restores:** keep B's `38:319` and `19:130` as MXFP4. The c2 donor has no observed IQ
  rows for them, and B's layer-prior-only IQ2_XS diagnostic had relative RMSE ≈0.54 and 0.51 on
  their routed decision rows. That is not a production IQ alternative or proof that calibrated
  IQ would fail; native is the evidenced, encodable choice on the frozen inputs. No other absent
  experts are restored. Preserve every W0 native, including the ablated BOS carriers.
- **Strong targets, guessed codecs:** `38:215` and `37:16` get IQ2_XS/IQ2_XS, not B's native
  copies. The former changes down only (+368,640 B); the latter changes both (+1,566,720 B).
  These choices save 17,141,760 bytes versus the two B promotions. Nothing establishes that they
  reproduce native's gain. Test them first against the measured native controls; if they lose the
  gain, reprice B's native map and defer the guessed raises before sacrificing measured benefit.
- **Funding:** retain B's seven actual drops, including `31:189`, and no other drops. They are
  qualified only as part of B; the absence of an individually measured regression is not a
  per-record ablation. No core or protected row is dropped. All three maps keep 9,358 records,
  including 225 native, with maximum logical width 295.
- **Other IQ choices are guesses:** greedy by heuristic marginal damage per added byte. The
  score starts with c2 same-input codec exceedance fractions (served and pooled, shrunk for low
  support), corroborating BOS/MASSIVE flags and signed attribution. Attenuate the wide-null and
  multi-identity SCREEN2 cases; do not borrow removal scores as codec gain. Weight source
  outliers only as bounded salience; backfill exposed L10–29 records with the band prior. The
  score gives both planes equal initial repair value absent an intervention, discounts the
  XXS→XS step, and prices each step by its actual plane delta. This makes the down-first bias a
  price decision, not a claim that down is more damaged. The larger tiers retain earlier raises
  and have 465 and 1,733 exploratory IQ rows respectively, beyond the screen-informed guesses.
  All IQ trials still require encoder provenance and behavioral validation.

| Codec | Gate/up bytes | Down bytes | Matched pair bytes |
|---|---:|---:|---:|
| IQ1_M | 5,160,960 | 2,580,480 | 7,741,440 |
| IQ2_XXS | 6,082,560 | 3,041,280 | 9,123,840 |
| IQ2_XS | 6,819,840 | 3,409,920 | 10,229,760 |
| MXFP4 | 12,533,760 | 6,266,880 | 18,800,640 |

Each delta is target gate/up plus target down minus the current W0 payload (full cost on a
restore). Phase 1 never mixes MXFP4 and IQ within a record. Native is 5090-only and unmirrored;
IQ may go on any card. A native restore consumes the whole record on the 5090 regardless of
where savings occur. The historical campaign ceiling is **82,389,196,800 bytes**. The +1/+3 GB
maps violate it; they need a separately authorized ceiling and real three-card admission at the
same KV capacity, with actual graph/workspace reserves, mirrors and codec launch classes priced.
Even the margin map has not passed that admission.

## PM6 disposition

Keep the expanded map as the starting point, not as a qualified loop fix. In paired cold
replay, the expanded arms tracked the source better than cal1 at the loop windows, but no
expanded arm won across contexts. Very low full-vocabulary KL at saturated windows did not
imply accurate think-close or EOS scores. The four raises and the subsequent seven drops were
joint, conditional contrasts; neither cleared the historical ATTR decision-score floor. PM6
had no matched repeat of its own and no calibrated KL floor. It was teacher-forced, not a
serving or loop-rate measurement.

Keep the ATTR calibration evidence separate from PM6. Test the two cheap IQ substitutes
against their native controls first. Test admitting `18:307` and then `19:237` individually;
these are route-exposure nominations, not measured gains. An isolated native add-back tests
admission plus source precision, not admission alone. Do not assign native capacity until an
admission-only control with supported packed weights is available and the gain is confirmed.
Keep `15:77`, `14:98` and `12:132` at their current precision and off the funding list; use
individual removals to test the cost of losing their slots. Keep other repeatably exposed
records out of donor selection, and revisit the funding drop with observed loop exposure before
approval. Unobserved window exposure does not make any other drop safe: prefix and indirect
route effects remain possible. Do not infer a broad layer promotion from late amplification.
The priced maps above remain unchanged; record-level evidence stays in the private PM6 readout.

## Evidence and column provenance

`private/c4sel/records.csv` has all 40 × 384 source IDs, including absent records. `id` is
canonical `layer:expert`; blank means unavailable/not applicable, not zero. Structured cells are
JSON. Boolean screen/set memberships without an entry are unflagged, not proof of no damage.
Evidence joined by source ID is direct only within the named intervention and baseline.

| CSV columns | Source and meaning |
|---|---|
| `id`, `layer`, `expert`, `cal1_core`, `w0_*`, `b_pair`, `c2_pair` | W0/B directories and step-1 freeze/native/protection manifests; c2 keep/native and layer-default pair. `w0_status` distinguishes inherited IQ, extra IQ, native, absent. |
| `donor_routes`, `iq_rows_observed_in_donor` | c2 `worker/support.json`, indexed by c2 `freeze.json:ordered_keep`; ordinary, turn counts, unweighted. Observed-row eligibility is not the encoder's seal/provenance audit. |
| `weight_{gate,up,down}_*` | Existing `scan-dense-routed.jsonl`: RMS, absolute max, counts at source `M = max(R,C) ≥ {10,16,32,64}`, retained count and largest retained source ratio and coordinate. Six repeated jobs discarded by `(job, exact sorted JSON value excluding secs)` per gate-tooling `e84111b91`; 40 routed jobs, 46,080 unique matrices. No packed coefficient error was reconstructed. Existing `cands-dense.json` has only non-routed decoded candidates. `scan-engram.jsonl` is separate table-row/column data, with no expert key; no attach, byte spend, or bulk reread of that scan. Dense/head/Engram context must not be fanned out as routed damage. |
| `screen2_{c2,rm}*`, `screen2_null_tail_layer`, `screen2_offroute_null_tail` | `screen2.json` (analyze3), `screen2-post.json`, and `screen2-nulltail.json`. Counts and empirical rank/z on c2's packed treatment and removal, same-slot BOS controls, nomination places and number of null identities `q`. Null-tail tuples: share, count, draws. L19 and L36–39 are unreliable for negative inference. |
| `massive_set_{a,b}`, `massive_flag`, `massive_events` | `DIAG-C3-MASSIVE.md` §1 and archived `flags.json`. Counts and worst same-input removal/codec/peak/update damage from c2, not observed W0 repair gains. Synthetic set A restores some BOS/delimiter sinks; the decision-metric add-backs did not beat noise. Set-level `val-errors.json` is in the private ledger. |
| `bos_{c2,add3}_{full,packed}` | `c2-bos14-162448/{decomp,decomp-add3}.json`: full and packed BOS route weight, status, output magnitude and peak-channel contribution, in each arm's own stream/channel. `step0_*` comes from W0 `step0/screen.json`; `historical_iq2_max_clip_rel` from the [damage record](deepseek-1214-quantization-damage.md), Step 3. |
| `census_dominance` | `census-full.json:flagged_records`, full-model control/BOS/content route-share evidence by class and tier. Dominance is not precision damage. |
| `attr_cal034`, `attr_cal034_measured` | `val-case034/{attr,report}.json`: c2 first-order whole-record `(think-close, EOS)` nats, direct and redistributed, plus measured single swaps where recorded. Below ≈10–20 summed nats, single-context changes were not distinguishable from route/index drift. |
| `attr_w0_{replay,heldout,gctxa}` | `holdout/holdout-{all,c3half}.json` and `gctxa/holdout-71-81.json`: record-level source intervention only, for measured arms; the latter has just one single. Joint and band evidence does not imply equal or independent gains per member. |
| `band_b2r*`, `band_a_g875_heldout_recovery` | `res-b2r.stats.json` and `DIAG-C3-PEAKLINK.md` §5 (`res-a-r03`, `res-a-r16`, `res-a-5090`); contextual recovery by 10-layer arm, never a per-expert label. Run b split (queue 12-19 21:23, damage record): ~87% kept-expert codec / ~13% pruning, dense/head near zero on calibration. `b2r`: L10–19 alone had both calibration decision intervals above zero. Run a: L20–29 is comparably important for the long incident; L10–19 can hurt first-content closure. Use neither split as a universal intervention law. |
| `p4a_{03n,03u4n}_*` | W0 `step4/precision.json` and B `step4-attempt-3/precision.json`. Record-keyed severe errors and diagnostic IQ2-vs-source relative RMSE are direct joins. Sink failures are residual observations, not route attribution: layer counts and same `(layer, stream, channel)` overlaps with c2's BOS peak are context only. |
| `cost_bytes_*`, `iq_heuristic_damage`, `draft_*`, `last_marginal_score_per_mb_*` | Exact signed plane-byte deltas for all ten valid pairs and applicable inherited/drop actions; some priced pairs need donor/approved calibration or violate policy. Draft columns give selected choice, evidence class and W0 delta. The score-per-MB column is for the last step actually purchased in that tier; omitted for fixed edits and unchanged steps. |

`sinks-by-layer-channel.csv` groups recorded failures by pack, sweep, layer, HC stream and hidden
channel, with count, sign flips, and mean/max relative error **among failures only**. The archive
contains no per-channel passing denominator or routes, and sweep ordinals are not assumed to pair
between runs. B has 408,512 failures out of 13,470,523 massive observations, concentrated in
L27–39. W0's file was not yet published at the initial join; `ledger.json:precision` is the
status authority. A precision-only refresh adds W0 when available; it does not alter the maps.

## Evidence gaps and measurements

1. **PM11 and IQ substitution (later `pm11-projection-probes` unit).** The C4 queue's
   `downstream-ablation` is only a native-vs-W0 downstream precursor on held-out `rows/tc` and
   `rows/eos`, not this projection probe. Start with the two source-proven kept records and a compact
   panel of high-margin IQ nominations (L10–19 calibration, L20–29 incident, late direct
   attribution, BOS controls and route-matched quiet controls). Use frozen W0 replay activations,
   exact IDs, router weights, and source-calibrated packed candidates. Measure each record on the
   same input for W0, gate/up-only raise, down-only raise, and both; use XXS and XS where they
   actually raise the starting codec. Repeat the four-way factorial with source MXFP4 replacing
   IQ on each plane in the **reference** path only. Gate and up must change together for a
   candidate pair. Compare to the source expert's clamped SwiGLU result, respecting activation
   casts; report routed output relative RMSE, signed deltas on failing sink channels, and
   gradient-dot-output deltas for decision and loop-entry rows. Report the interaction term
   `both − gate_up_only − down_only + W0` on the same observable. Do not infer attribution by
   dividing whole-record benefit by plane bytes.
2. **Does the isolated repair survive replay?** Freeze panel/splits and repeat W0/null in the
   same forward run. Compare B's four native controls with the two max-IQ substitutes and with
   small grouped high-rank IQ swaps. Start with fixed routing/index selections for local
   causality; rerun winners with dynamic routing and index top-k on held-out replay. Compare
   session-paired recovery and bootstrap intervals for `rows/tc`, `rows/eos`, DSML decision
   margins and loop-entry continuation margins. Include unsaturated long contexts; forced EOS
   and nearly saturated short replay probes do not localize gains. Before proposing PM11, require
   repeated cases where one source plane retains both-plane native's downstream benefit beyond
   the null floor, and best allowed IQ falls short. Price bytes saved per repaired record (2/3
   or 1/3 native-plane costs) and check actual 5090/helper allocation and launch overhead; only
   then consider hybrid native/IQ runtime changes or a HIP native kernel.
3. **Sink, pruning and budget controls.** Join W0 4a when published; compare failure populations
   against B on the same view/family inputs, not inferred channel rates. Trace shifted late
   channels back to the first divergent upstream residual and route/index margin; patch that
   record/plane on the same inputs, then reroute to distinguish local error from accumulated
   drift. Confirm BOS/native controls and isolate B's funding drops (W0 or B with identical
   variant costs plus a drops-only/restored-drops arm). A lower sink-error count alone is not a
   reason to change a codec. Admit any owner-selected map with the replay-scoped mixed-format
   and equal-content controls; then step 3, paired 4a KL, 4b judged leaks/tool calls/answer
   completeness, and matched multi-context visible loops and server retries vs B/cal1. The
   PM6 loop-leading probes nominate records for a separate, matched loop replay; the held-out
   ATTR decision rows alone cannot qualify a loop fix. Do not start packing or claim
   qualification from this draft.

## Reproduce on CPU

From `deepseek-1214-c4sel`, use the converter's Python 3.11 environment (with NumPy):

```sh
umask 077
CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  chrt --idle 0 ionice -c3 python3.11 -B -m tools.reference.deepseek_v4_1_flash.select_candidate4 \
  --max-c2 ../deepseek-1214-max-c2
```

Once W0 publishes its precision report, repeat with `--refresh-precision` to reuse the record
join and update only the 4a evidence. The generator reads small directory/ID payloads and archived
reports, not source shards or weight planes, and writes only under `private/c4sel/`.
