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

New candidate campaigns live on NVMe where production can read them: link `out/tmp-vw/runs/max-<id>`
to `/ssdpool2nvme/local_llm/ninfer-dylan/models/deepseek-1214-packs/max-<id>/`, which the serving
container mounts read-only as `/models/deepseek-1214-packs/max-<id>/`. The swap writes, verifies and
publishes inside the campaign's `step2/`, so its output follows that link. Every Engine open of a
pack runs a synchronous full-file `O_DIRECT` content fingerprint (about 77 GB for cal1 and 94 GB for
decomp). On the HDD pool those scans pushed a 03u4m step 3 command past the 20-minute heartbeat
window (`DIAG-03U4M-STEP3.md`). A pack seal binds the instance by stat identity (device, inode,
size, mtime, ctime), so a sealed pack cannot be copied, moved to another pool or hard-linked (the
link changes its ctime) and still pass the gates; build it where it will be gated and served. The
production launcher verifies no seal. `max-1214-protected-03n` is W0 swapped from its sealed HDD
instance onto NVMe with no record changes.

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

## c3b: W0 + SET_A as native (`max-1214-protected-03b`)

SET_A is from `DIAG-C3-MASSIVE.md` section 1 and has 38 records. 3 of them (14:199, 16:3,
18:350) are already W0 natives, so 35 are added to W0's 16 native precursors:
`$p/max-profile-inputs-max-1214-protected-03b/native-precursors.json`. The campaign directory
links to the media pool, and step 0 is a copy of c3's. The step 1 `--freeze-only` (CPU) uses
the same proposal keep and the audited fit rule.

- Natives: 258 (W0 223 + 35). Native bytes rise from 4,192,542,720 to 4,850,565,120
  (+658,022,400 = 35 × 18,800,640). There are 1,641 extras and 23 wide layers.
- Durable routed bytes are 82,386,616,320, which is 1,474,560 above W0 and 2,580,480 under the
  82,389,196,800 ceiling. The Hot mirror floor is 0.
- Changes against W0: 22 pruned → native (c2 never routed them, so no IQ codec applies),
  13 iq → native, and 64 iq → dropped. No core, protected or census tier-1 record is dropped.
- Dropped extras: 0:190, 0:312, 1:171, 1:238, 1:285, 2:39, 2:215, 2:250, 3:101, 3:341, 4:87,
  4:255, 4:356, 5:309, 6:13, 6:62, 7:272, 8:191, 9:305, 10:105, 11:123, 12:132, 12:195, 13:31,
  13:323, 14:123, 14:356, 15:17, 15:265, 16:294, 16:307, 16:313, 17:10, 17:152, 17:198, 18:135,
  18:168, 18:213, 21:38, 21:330, 21:347, 22:297, 23:23, 24:281, 24:289, 24:302, 24:343, 25:355,
  27:66, 27:228, 28:68, 29:17, 29:165, 30:0, 31:3, 31:300, 31:327, 33:288, 38:9, 38:28, 38:110,
  39:172, 39:197, 39:252.
- Step 1 `--reuse-collection max-1214-protected-02` adoption record: PASS. c3b stays a staged
  freeze. It is not published until the add-back verdict (w0 vs w0b vs w0a) favours SET_A.

## Record swaps from W0

A swap base needs only its published step 2 pack seal (supervised PASS, sealed importance, and
the artifact instance by stat identity), not step 3. It also needs a recorded SHA-256 of that
sealed instance, taken once on the CPU through a descriptor that has the seal's identity:

```sh
nice -n 19 ionice -c3 python3 out/tmp-vw/max_profile.py 2 --seal-pack-digest max-1214-protected-03
```

The swap converter checks all of the following before it uses the base:

- the seal and digest record bind each other;
- the base step 1 freeze is the sealed one;
- the collection imatrix is the sealed `importance.imatrix_sha256`;
- the streamed base SHA-256 equals the digest;
- the copied embedding is the sealed BF16 embedding.

It hashes every object it writes, router objects included. It publishes the output, rereads it
through one descriptor, and records that instance's identity as `output_identity` in
`swap-receipt.json`. `max_pack.py` seals only that instance, and only a `sealed-adoption` receipt.

A supervised swap (for example c3b, once it is approved) uses the campaign's own step 1 record:

```sh
max_profile.py 2 --execute-reviewed --keep <proposal> --swap-base max-1214-protected-03 \
  --payload-source-receipt <source-copy-v2.json> max-1214-protected-03b
```

The final candidate's target map is W0 plus every verified find. It is gated once, on its
single final swap.

### Byte-exactness proofs (CPU, before the first sealed swap)

1. **W0 → c2 freeze.** Use a target map: 12 native → dropped and 27 dropped → iq. Compare the
   whole output byte for byte with c2's sealed superset, after first checking that superset
   against its own authority. Both freezes have a Hot floor of 0, sorted keeps and a BF16
   embedding. This proof covers relocation, inherited bytes, fresh IQ, routers and framing.
2. **Mixed target map.** `out/tmp-vw/swap_proof2_map.py` (`--cal1-base`, `--base-step1` W0,
   `--donor-step1` c2, `--out`) writes the map and refuses one that misses any route. The
   required routes are:
   - core iq → native;
   - extra iq → native;
   - dropped → native;
   - dropped → iq;
   - extra iq → dropped;
   - a 224 ↔ 320 router bucket crossing;
   - in every extra IQ or native plane that a changed record leaves or enters, copied records of
     that plane on both sides of it.

   The map from W0 has 10 records, including 0:2 core → native, 1:96 extra → native, 2:133
   pruned → native, 3:13 and 3:307 → iq, and 4:32 dropped. It also drops 6:266, 6:279, 6:293
   and 6:334, which takes layer 6 from 320 to 224 rows. Run the swap with
   `--target-map --unsealed-experiment`. The oracle is an independent full `pack_1214_delta` run:
   - `--profile decomp`, `--source-bf16-embedding`;
   - `--source /ssdpool2nvme/local_llm/models/deepseek_v4.1_flash_1214`, the canonical checkpoint
     that the audit binds, with the media-pool copy only through `--payload-source-receipt`;
   - `--collection $p/max-profile-max-1214-protected-02`, c2's sealed collection (the swap uses
     the same one);
   - `--collection-freeze` and `--collection-native-keep` set to c2's step 1 `freeze.json` and
     `native.json`;
   - `--freeze`, `--keep` and `--native-keep` set to the derived `freeze.json`, `keep.json` and
     `native.json`, and `--hot-mirror-min-bytes` set to its floor (0);
   - `--adopted-collection` set to the derived `swap-collection.json` (no
     `--unsealed-experiment`, because the record pins the adoption);
   - `--base` set to the cal1 base with DSpark, plus the canonical manifest and audit receipt.

   `cmp` the two files and time the swap. Refusals run as separate negative checks:
   - native → iq for a W0-only native;
   - a core drop;
   - a foreign codec;
   - seal or digest bytes that are not the admitted ones.

   W0 native → iq is a refusal with this donor. These proofs do not qualify that transition for
   other bases.
3. **`--prove-layer`.** Run it on a wide layer whose extra IQ records give a proper strided
   subset, with one layer per distinct gate_up/down codec pair. The layer must be 0–39 and the
   stride at least 2. Each run compares the
   full-layer encode with a strided subset and with a one-record encode.
