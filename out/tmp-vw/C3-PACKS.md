# Candidate 3 packs: W0 (sealed) and W1 (turn-control weighted importance)

Started 2026-12-19 17:40 US Central. CPU only, on the HDD media-pool source copy. Calibration
data is private; this file has aggregates only.

## Arms

| Arm | ID | Keep | Importance | Seal |
|---|---|---|---|---|
| W0 | `max-1214-protected-03` | c2 + 12 tier-1 native records | c2's sealed collection, adopted | sealed campaign |
| W1 | `max-1214-protected-03-tcw` | same as W0 | anchors at about 15% of the importance mass | unsealed experiment |

### Protected additions (coordinator, 2026-12-19 ~17:55)

The 12 tier-1 records in `c3-census-flagged.json` match the requested list exactly. All 12 are
pruned in c2. They are added as source MXFP4 (`explicit_upgrades`, with c2's 4 precursors):

0:16, 11:335, 14:199, 16:3, 16:375, 18:315, 18:350, 19:316, 21:43, 23:315, 23:319, 26:31.

Native input: `$p/max-profile-inputs-max-1214-protected-03/native-precursors.json` (16 rows:
c2's 8:237, 10:102, 10:278, 39:182 plus the 12).

### Freeze result (`--freeze-only`, CPU)

- 223 source MXFP4 records (c2 211 + 12), 1,683 extras (c2 1,698), 21 wide layers.
- Native payload 4,192,542,720 B; durable routed weights 82,385,141,760 B; 4,055,040 B under the
  82,389,196,800 B ceiling. Hot mirror floor 0.
- The existing audited fit rule (80/20 work/decomp mass per byte) dropped 27 discretionary
  extras; no core or protected record was dropped:
  0:14, 0:53, 0:358, 1:165, 1:279, 2:257, 2:340, 3:13, 3:307, 6:180, 7:103, 7:356, 8:167,
  11:249, 12:338, 15:11, 15:29, 17:49, 17:61, 17:68, 18:360, 22:174, 24:50, 29:64, 29:213,
  35:378, 36:329.
- Every IQ record of the c3 keep is in c2's keep, so c2's collection observed all of them.

## Seal handling

**Source path.** The calibration audit binds the canonical NVMe checkpoint by path and by each
shard's (device, inode, size, mtime, ctime), so neither a path override nor a bind mount of the
HDD copy can pass it. The audit therefore still runs against the canonical path (stat only, no
payload reads). Payload bytes come from the media-pool copy via `--payload-source-receipt`.

**Identity proof** (`tools/convert/deepseek_v4_1_flash/source_copy.py`, receipt v2
`/mnt/mediapool/jared_things/local_llm/deepseek-1214-packs/source-copy-v2.json`):
- `hash` reads every file of one tree in full through an open descriptor (fstat before and
  after, path stat after) and records SHA-256, git blob SHA-1 and the stat identity; it runs
  once per tree. The canonical side runs under both GPU locks, so nothing else streams the NVMe.
- `merge` requires equal file sets and sizes and equal SHA-256 for every file (index
  included), matching Hugging Face etags on every shard, records each shard's header SHA-256,
  and rechecks both trees' stat identities.

**Reading the copy.** In `pack_1214_delta` (and the BF16 embedding checks in `max_pack.py`),
`VerifiedSource` is the only payload reader for a copy. It rechecks both trees' identities,
copies every non-shard file through a checked descriptor into a private snapshot (hashed against
the receipt) that serves path-based readers such as the llama.cpp metadata loader, opens each
shard once, checks the descriptor's identity, and maps that descriptor; headers are hashed and
tensors read from the mapping. Closing rechecks every held descriptor and both trees before
the pack is published.

**Importance provenance.** Every source BF16 pack receipt (`pack-result.json`, then the
published step 2 verdict) records `importance.kind` (`sealed`, or `unsealed-experiment` for
reweighting or an adoption without a step 1 record) and the stat identity of the descriptor
through which the packer mapped and verified the artifact. Step 2 publication requires `sealed`
and that `superset.ninfer` is still that instance; `max_pack.py --check-packed` compares the
receipt with the identity of the descriptor it verifies; every later step's predecessor check
requires the same instance. Both packers refuse reweighting with a step 1
adoption record and require `--unsealed-experiment` for any unsealed input. c2's pack seal
predates these fields and is checked in its original form; c2 is never repacked.

**Importance.** The campaign uses c2's sealed collection as the coordinator directed.
MAXPROFILE notes that a changed keep shifts routes, so this is an explicit operator decision,
not a collection under c3's routing. Step 1 is published with
`--reuse-collection max-1214-protected-02`, on CPU and without GPU locks:
- c2's seal is re-audited against c2's own freeze, keep and overlay;
- step 1 checks that c2's collection observed every IQ record of the new freeze;
- it seals `step1/collection.json` with the donor ID and the freeze, overlay and imatrix
  SHA-256 values.

Steps 2 and later reread that record. They audit the donor collection, not the c3 keep, and
read importance rows by source ID in c2's order. The diagnostic IQ2_XS controls for the 12 new
records, which c2 never routed, use the collector's 128-row layer prior alone.

**Output location.** `out/tmp-vw/runs/max-max-1214-protected-03` is a symlink to
`/mnt/mediapool/jared_things/local_llm/deepseek-1214-packs/max-1214-protected-03/`, so every
step writes to the media pool. Step 0 is a copy of c2's (as c2 copied c1's).

**Harness commits.** a29c821f1 (reviewed NO-GO), fixes 6960cd209 and ffd64e022 (NO-GO), and
the combined fix commit for the final W0+W1 re-review.

**Limitation.** The packer still reads the cal1 + DSpark base artifact (about 85 GB, read twice)
from NVMe; only the checkpoint source moved.

## Commands (W0)

```bash
cd /ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-1214-max-c2
umask 077
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
p=$HOME/ai/deepseek-1214-calib/private
keep=$p/turnctl-keeps/s-fill-protected.json
native=$p/max-profile-inputs-max-1214-protected-03/native-precursors.json
id=max-1214-protected-03
D=/mnt/mediapool/jared_things/local_llm/deepseek-1214-packs
L=/ssdpool2nvme/local_llm/ninfer-dylan/out/tmp-1214/llama.cpp
P=/ssdpool2nvme/local_llm/ninfer-dylan/out/tmp-1214/pipeline/.venv/bin/python3.11
copy=$D/source-copy-v2.json
nice -n 19 out/tmp-vw/1-max-collect.sh --freeze-only --keep "$keep" --native-keep "$native" "$id"
# Source identity: one full read per tree, the canonical one queued under both GPU locks.
nice -n 19 ionice -c3 env PYTHONPATH=$PWD:$L:$L/gguf-py $P -m tools.convert.deepseek_v4_1_flash.source_copy \
  hash /mnt/mediapool/jared_things/local_llm/models/deepseek_v4.1_flash_1214 $D/source-side-copy.json
flock /tmp/ninfer-gpu-queue.lock flock --exclusive /ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock \
  nice -n 19 ionice -c3 env PYTHONPATH=$PWD:$L:$L/gguf-py $P -m tools.convert.deepseek_v4_1_flash.source_copy \
  hash /ssdpool2nvme/local_llm/models/deepseek_v4.1_flash_1214 $D/source-side-canonical.json --threads 4
nice -n 19 env PYTHONPATH=$PWD:$L:$L/gguf-py $P -m tools.convert.deepseek_v4_1_flash.source_copy \
  merge $D/source-side-canonical.json $D/source-side-copy.json "$copy"
# After review GO:
nice -n 19 out/tmp-vw/1-max-collect.sh --execute-reviewed --keep "$keep" --native-keep "$native" \
  --reuse-collection max-1214-protected-02 "$id"
nice -n 19 out/tmp-vw/2-max-pack.sh --execute-reviewed --keep "$keep" \
  --payload-source-receipt "$copy" "$id"
```

## W1 importance

The sealed collection stores only the combined imatrix O + 4T, where O is the ordinary rows and
T is the 601 anchor rows. `support.json` has per-expert ordinary and turn route counts but no
per-anchor sums, so the turn partition cannot be separated on the CPU.

The 99 calibration sessions that contain anchors cover 1,347,534 tokens up to their last
anchor, out of 1,804,150 calibration tokens. Rebuilding T needs a forward over those causal
prefixes, which is GPU work; a CPU forward of that size is days.

The plan is a partition collector run under c2's frozen keep, so routing is identical to the
sealed collection. It writes O and T separately, and O + 4T must reproduce c2's imatrix. W1 then
uses O + w·T with w = 289: 289 × 601 / (982,490 + 289 × 601) = 15.02% of weighted rows,
against 0.24% now. This needs one GPU booking.

### Commands (W1, after the W1 GO; collector at lowest queue priority)

```bash
nice -n 19 python3.11 out/tmp-vw/w1_partitions.py max-1214-protected-02 \
  --log-dir $p/w1-partitions-log --execute-reviewed
nice -n 19 env PYTHONPATH=tools/reference/deepseek_v4_1_flash:../deepseek-1214-measure \
  ../deepseek-1214-measure/out/tmp-measure/.venv/bin/python3.11 \
  tools/reference/deepseek_v4_1_flash/turn_weighted_imatrix_1214.py \
  --collection $p/max-profile-max-1214-protected-02 --partitions $p/max-partitions-max-1214-protected-02 \
  --turn-weight 289 --out $p/w1-turn-weighted
# Pack: max_pack.py directly, into $D/max-1214-protected-03-tcw, with c3's step 1 files,
# --collection-freeze/--collection-native-keep (c2), --weighted-importance $p/w1-turn-weighted,
# --source-bf16-embedding, --payload-source-receipt "$copy" and --unsealed-experiment.
```

## Progress

- 17:46 c3 campaign directory and step 0 copy created; freeze staged (CPU).
- 17:47 source copy hashing started (HDD, 2 threads, about 1.5 h).
- ~18:15 adoption audit CPU check: c2 as donor exit 0; c3 as donor (negative control) exit 1.
- Harness commit a29c821f1; review NO-GO (source seal, adoption pins, IQ subset, test).
- 18:09 v1 hasher stopped; v2 copy side started (HDD); canonical side queued under both locks.
- Fix commits 6960cd209 (W0) and ffd64e022 (W1); re-reviews NO-GO (descriptor-bound reads,
  receipt-carried unsealed state, private-tree symlinks, runbook).
- 18:38 copy side hashed (85 files).
