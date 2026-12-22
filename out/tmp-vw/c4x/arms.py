"""Weigh the keep list by workload and write the test arms for forward.py (CPU only).

A workload's share of a layer is the router weight that the full model gives each of the 384 experts
on the rows that serving runs there. Layers 0-19 see prompt and reply rows (reply rows count four
times, as in the v4 selection); layers 20-39 see reply rows only, because replay prefill skips them
for all but the last 128 prompt rows. "Missed" is the share that falls on removed experts.

`--turn W` adds the turn control of thinking-off conversations as a workload of its own with weight W, beside
the others. It is for lists that must protect turn starts; its rows come from collect.py.

Every share is measured on two halves with no common task. An expert enters on the smaller of its two
half values and leaves on the larger one, so a swap must hold in both halves. That holds for `swap` and
`mix`; `final` takes the mean of the halves.

usage: arms.py report  [--routes DIR]...           tables; numbers only
       arms.py final   OUT.json --drop-error X [--gate-factor G] [--core RULE] [--routes DIR]...
                                                   the keep list with a codec for each plane. RULE for
                                                   the 192 experts a layer that cal1 keeps: `free`;
                                                   `kept`, in any codec; `default`, kept in cal1's codec
                                                   and bytes or raised to 3 bits; `frozen`, not even that
       arms.py ladder  DIR [--core RULE] [--routes DIR]...
                                                   one list for each removal price in PRICES, and a table
                                                   to choose from once `price` has measured it
       arms.py cover   FILE [--also FILE...] --routes DIR...  which codecs the router weight of turn control meets, for
                                                   lists and for test arms; at 3 bits or better, at 1-2
                                                   bits, and removed
       arms.py compare A.json B.json [--routes DIR]...
                                                   two outputs of `final`: what changes, and the cost
       arms.py price   ARMS.json --results DIR...  --drop-error for `final`, from the scores of the mix
       arms.py plane-factor PLANES.json --also ARMS.json --results DIR...
                                                   --gate-factor for `final`, from the coding scores of the plane
                                                   test and of the mix
       arms.py reencode OUT.json --donor NAME=DIR [--mixes]
                                                   03u4n with the same experts and codecs, encoded anew;
                                                   with --mixes also under two of the mixes
       arms.py listed  FINAL.json OUT.json --donor CODEC=DIR...
                                                   the output of `final` as one test arm, from one
                                                   directory of encoded experts for each 1-2-bit codec
       arms.py raises  OUT.json --also LIST...     for each output of `final` an arm with only its 3-bit
                                                   experts and its removals; needs no encoded experts
       arms.py downgrades FINAL.json OUT.json --also DIR
       arms.py vq4 DIR OUT.json [--also FEEDBACK_DIR]
       arms.py common FIRST.json OUT.json --also SECOND.json
                                                   03u4n with only the worse codecs of a list, encoded in DIR
                                                   by encode_worse.py
       arms.py fallback OUT.json [--routes DIR]... the first two mixes without removing any of cal1's experts
       arms.py planes  OUT.json [--routes DIR]...  the bytes of the smallest mix on one plane pair
       arms.py mix     OUT.json [--routes DIR]...  how many experts at 3 bits: each arm raises more of
                                                   the most used ones and drops the least used to pay
       arms.py demote  OUT.json [--donor NAME=DIR] groups of source-precision records in a lower
                                                   codec, by plane (default: the pack's IQ2_XS copies)
       arms.py swap    OUT.json --routes DIR...    keep-list swaps at the pack's byte total
       arms.py layers  OUT.json --band A-B         one arm per layer: its kept records at source
       arms.py encode  OUT.json --band A-B --donor NAME=DIR...
                                                   the band's compressed records re-encoded, one arm
                                                   per donor, beside the same records at source.
                                                   DIR holds layer-LL.gguf files and ids.json, the
                                                   expert IDs of each layer in file order

A list (the output of `final`) is JSON. `mxfp4` holds the experts kept at source precision and `codecs` all
other kept experts, as "LAYER:EXPERT" in the checkpoint's own numbering: [codec of gate and up, codec of
down], each iq1_m, iq2_xxs, iq2_xs or mxb3. An expert in neither is removed. The two sets are disjoint.

A list saves its inputs, so `final OUT.json --as LIST.json` makes it again. A workload has a say only once its
collection is complete; `final` and `ladder` stop when a weighted one lacks routes, unless --without names it.
`--no-worse A-B` (default 38-39) are the layers where no expert may get a worse codec than in 03u4n, and `--worse-limit X`
limits the coding router share on such experts in all layers.

`--stay-near LIST` keeps an earlier list's codecs and removals unless another choice is better by the part `--stay`, so that
few planes need encoding again. `--total BYTES` sets the size of all experts.

`cover` and `ladder` also show the modelled decode speed against 03u4n. `--speed-loss 0.05` makes `final` and
`ladder` lose at most 5% of it, and `--cost FILE` replaces entries of the cost model.

--errors '{"iq1_m": 0.11, "vq4b6": [0.09, 0.115], ...}' replaces the codec errors in every command, for a better
encoder; a pair is for gate and up, and for down.
"""

import argparse
import contextlib
import csv
import io
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import vq4

PRIVATE = Path("/home/battlefront/ai/deepseek-1214-calib/private")
PACK = Path(
    "/ssdpool2nvme/local_llm/ninfer-dylan/models/deepseek-1214-packs/max-1214-protected-03u4n"
)
V4 = PRIVATE / "corrected-calib-1214-v4"
LAYERS, N, DECODER = 40, 384, 20
REPLY_WEIGHT = 4
NATIVE_BYTES, XS_BYTES = 18_800_640, 10_229_760
SPARE_BYTES = 4_792_320  # What 03u4n leaves of the previous pack's routed bytes.
MAX_WIDTH = 320
MIN_REPLY_ROWS = 1000  # Below this, a workload has no usable reply rows for the decoder layers.
# Proposed, for the owner to approve. Tool use with thinking off outside decompiling (`off`) has no
# weight: the owner does not work that way. News requests that the app sends that way are `news`.
WEIGHTS = {"code": 0.60, "dec": 0.15, "offdec": 0.10, "news": 0.15}
# For the lists and the importance: a part of coding's weight goes to the sessions of 2026-12-21, which are few and unlike
# the other coding rows. Lists chosen on half of them also miss less on the other half.
LIST_WEIGHTS = WEIGHTS | {"code": 0.50, "work": 0.10}
# The part of a workload that its turn control gets, in the choice of experts and in importance, and
# the part of that for turn starts, where they are a kind of their own. Proposed.
CONTROL_SHARE, START_PART = 0.05, 0.4
REPLY_KINDS = ("control", "reasoning", "text", "tool_call")
KINDS = (
    *REPLY_KINDS,
    "context",
    "first",
    "tail",
    "start",
)  # `overlong` News reasoning is left out.
RESTORE = (31, 189)
BOOK_BYTES = 14_515_200  # One expert in MXB3_BOOK64.
# Importance-weighted squared error relative to the source, by codec (held-out planes, 2026-12-21).
# The vq4 codecs follow from the whole-expert output errors of ten held-out experts: vq4b6 has 0.62 of iq1_m's and 1.06
# of iq2_xxs's, vq4b7 0.94 of iq2_xs's and 0.71 of iq2_xxs's.
ERROR = {
    "iq1_m": 0.182,
    "vq4b6": 0.115,
    "iq2_xxs": 0.110,
    "iq2_xs": 0.082,
    "vq4b7": 0.077,
    "mxb3": 0.0124,
}
USED = ("iq1_m", "iq2_xxs", "iq2_xs", "mxb3")  # What a list may use without --codecs.
SEGMENT = {
    "iq1_m": 56,
    "vq4b6": 57,
    "vq4b7": 65,
    "iq2_xxs": 66,
    "iq2_xs": 74,
    "mxb3": 105,
    "mxfp4": 136,
}  # Bytes per 256 weights.
CODECS = list(SEGMENT)
PLANE_SEGMENTS = 2304 * 5120 // 256
TABLE_BYTES = {"vq4b6": 4096, "vq4b7": 4096}  # Stored once in every plane.
PRICES = (0.45, 0.6, 0.8, 1.0, 1.15, 1.25, 1.6, 2.0, 3.0)
# The pack's placement model of a decode or verification round, in microseconds. `--cost FILE` replaces any of
# these entries. The R9700 times of iq2_xs, mxb3 and mxfp4 were measured on 2026-12-21; its iq1_m and iq2_xxs, and
# those of the 5090, are scaled from a prototype by their ratio to iq2_xs, and vq4b6 and vq4b7
# have iq1_m's time for a byte.
# cost-measured.json holds times measured on 2026-12-21 and -22: R9700 at 4 and 12 routed columns, 5090 at 1 and 2
# tokens an expert with the kernels of codec-v7 (means; mxb3 on the 5090 from the earlier test).
COST = {
    # One read of an expert, [gate and up, down].
    "primary": {
        "iq1_m": [4.608, 2.797],
        "vq4b6": [4.690, 2.847],
        "vq4b7": [5.348, 3.247],
        "iq2_xxs": [5.958, 3.664],
        "iq2_xs": [5.918, 3.567],
        "mxb3": [7.709, 3.854],
        "mxfp4": [9.456, 4.728],
    },
    "helper": {
        "iq1_m": [9.597, 6.168],
        "vq4b6": [9.768, 6.278],
        "vq4b7": [11.139, 7.159],
        "iq2_xxs": [14.602, 7.993],
        "iq2_xs": [14.802, 8.098],
        "mxb3": [17.467, 8.733],
        "mxfp4": [22.267, 11.133],
    },
    "pinned": ["mxfp4"],  # Only the 5090 may hold these.
    "primary_bytes": 17_592_673_884,
    "fixed": [17.0, 30.0],  # A layer: shared experts on the 5090, the exchange with an R9700.
    "link": 1.85,  # A token column, mean of the two R9700s.
    "launch": [1.0, 2.5],  # One projection kernel; a codec in use needs two.
    "mixed": 5.0,  # More launches on an R9700 whose layer has several codecs.
    # Token columns with drafting for one and for four requests, and 03u4n's whole round. The rounds follow from
    # the packer's estimates of whole decode speed for draft-turn.
    "rounds": {"5": 13_700.0, "13": 24_400.0},
}
MIX = (1000, 2000, 3000, 4000)
MEASURED = {(38, 215), (37, 16), (38, 319), (19, 130)}  # Gains measured on held-out decisions.
CLIPPED = {(8, 237), (10, 102), (10, 278), (39, 182)}  # Peak weights that IQ2 clips.
LOOP_PROTECTED = {(15, 77), (14, 98), (12, 132)}


def set_cost(new):
    """Replace entries of `COST`; a table by codec keeps the codecs that `new` leaves out."""
    for name, value in new.items():
        COST[name] = COST[name] | value if isinstance(value, dict) and name != "rounds" else value


def plane_error(codec):
    """The error of a codec for [gate and up, down]. `ERROR` holds one number, or a pair where they differ."""
    found = ERROR.get(codec, 0)
    return tuple(found) if isinstance(found, list | tuple) else (found, found)


def plane_errors(codecs):
    """[gate and up, down] by codec."""
    return np.array([plane_error(c) for c in codecs]).T


def by_plane(values, codes):
    """`values` [plane, codec] at codec indices [plane, layer, expert]."""
    return np.stack([v[c] for v, c in zip(values, codes, strict=True)])


def read_json(path):
    return json.loads(Path(path).read_text())


def mask(lists):
    out = np.zeros((LAYERS, N), bool)
    for layer, ids in enumerate(lists):
        out[layer, list(ids)] = True
    return out


def served(context, reply):
    """Router share by layer on served rows; NaN rows where a workload has no evidence."""
    x = REPLY_WEIGHT * reply + context
    x[DECODER:] = reply[DECODER:]
    total = x.sum(1, keepdims=True)
    return x / np.where(total > 0, total, np.nan)


def extents(codecs):
    """Bytes of the [gate and up, down] plane of one expert in each codec."""
    return np.array(
        [[n * PLANE_SEGMENTS * SEGMENT[c] + TABLE_BYTES.get(c, 0) for c in codecs] for n in (2, 1)]
    )


class Pack:
    def __init__(self, codecs=USED, total=None, before=None, stay=0.0):
        # For new lists: the codecs they may use, the bytes of all experts if not 03u4n's, and an earlier list whose
        # codecs and removals they keep unless another choice is better by the part `stay`.
        self.codecs, self.total, self.before, self.stay = codecs, total, before, stay
        keep = read_json(PACK / "step1/keep.json")["kept_experts"]
        self.kept = mask(keep[str(i)] for i in range(LAYERS))
        self.native = mask(read_json(PACK / "step1/native.json"))
        self.protection = read_json(PACK / "step1/freeze.json")["protection"]
        self.core = np.zeros_like(self.kept)
        size, self.error, self.pairs = np.zeros(LAYERS), np.zeros(LAYERS), {}
        with (PRIVATE / "c4sel/records.csv").open() as stream:
            for row in csv.DictReader(stream):
                layer, expert = int(row["layer"]), int(row["expert"])
                self.core[layer, expert] = row["cal1_core"] == "True"
                if self.kept[layer, expert] and not self.native[layer, expert]:
                    size[layer] = float(row["w0_bytes"])
                    first, down = json.loads(row["w0_pair"])
                    self.error[layer] = 2 * plane_error(first)[0] + plane_error(down)[1]
                    self.pairs[layer] = first, down
        if not size.all():
            raise ValueError("a layer has no compressed record to price")
        self.bytes = size  # One compressed record; every record of a layer has the same codecs.

    def classes(self):
        """Why each source-precision record is stored that way."""
        groups = defaultdict(list)
        p = self.protection
        for layer, expert in map(tuple, np.argwhere(self.native).tolist()):
            if expert in p["confirmed_super"][layer]:
                kind = "super"
            elif (layer, expert) in MEASURED:
                kind = "measured"
            elif (layer, expert) in CLIPPED:
                kind = "clipped"
            elif expert in p["selector_protected_extras"][layer]:
                kind = "turn"
            elif expert in p["fit_extremes"][layer] + p["diverse_extremes"][layer]:
                kind = "extreme"
            else:
                kind = "bos"
            groups[kind].append((layer, expert))
        return groups


def v4_shares():
    split = read_json(V4 / "full/summary.json")["split_routing_mass"]

    def mass(half, domain, role):
        return np.array(split[f"{half}/{domain}/{role}"]["mass_by_source_expert"])

    return {
        name: [
            served(
                mass(h, domain, "context"),
                sum(mass(h, domain, r) for r in ("reasoning", "text", "tool_call")),
            )
            for h in "AB"
        ]
        for name, domain in (("code", "work"), ("dec", "decomp"))
    }


def traffic(weights, directories=()):
    """Router share on the reply rows that decode rounds run, over the weighted workloads."""
    whole = complete(directories)
    split = read_json(V4 / "full/summary.json")["split_routing_mass"]
    replies = {
        name: sum(
            np.array(split[f"{h}/{domain}/{r}"]["mass_by_source_expert"])
            for h in "AB"
            for r in ("reasoning", "text", "tool_call")
        )
        for name, domain in (("code", "work"), ("dec", "decomp"))
    }
    for sweep in sweeps(directories):
        for layer in range(LAYERS):
            saved = np.load(sweep / f"layer-{layer:02d}.npz")
            for name, values in zip(saved["classes"].tolist(), saved["mass"], strict=True):
                workload, kind, _ = name.split("/")
                if kind in REPLY_KINDS and workload not in ("code", "dec") and workload in whole:
                    replies.setdefault(workload, np.zeros((LAYERS, N)))[layer] += values
    parts = {n: x for n, x in replies.items() if n in weights and x.sum(1).all()}
    share = sum(weights[n] * x / x.sum(1, keepdims=True) for n, x in parts.items())
    return share / share.sum(1, keepdims=True)


def hits(share, columns):
    """Chance that a round of `columns` tokens reads an expert; top-6 routing."""
    return 1 - (1 - np.minimum(1, 6 * share)) ** columns


def layout(pack, changes):
    """Codec index of [gate and up, down] for every expert of a list or of 03u4n; -1 where removed."""
    out = np.full((2, LAYERS, N), -1)
    if "codecs" in changes:
        for record in changes["mxfp4"]:
            out[(slice(None), *map(int, record.split(":")))] = CODECS.index("mxfp4")
        for record, pair in changes["codecs"].items():
            out[(slice(None), *map(int, record.split(":")))] = [CODECS.index(c) for c in pair]
        return out
    for layer, pair in pack.pairs.items():
        out[:, layer, pack.kept[layer]] = [[CODECS.index(c)] for c in pair]
    out[:, pack.native] = CODECS.index("mxfp4")
    return out


def round_times(pack, changes, share):
    """Modelled microseconds that a round spends on experts, for each round size.

    The traffic of removed experts moves to the kept ones in proportion. The 5090 holds the experts that
    save the most R9700 time for each byte, the two R9700s share the others evenly, and a layer takes as
    long as its slowest GPU. The host tail is left out. The packer's own tool has the server's placement.
    """
    codecs = layout(pack, changes)
    kept = codecs[0] >= 0
    share = np.where(kept, share, 0)
    share = share / share.sum(1, keepdims=True)
    cost = np.array([[COST[gpu][c] for c in CODECS] for gpu in ("primary", "helper")])
    read = cost[:, codecs[0], 0] + cost[:, codecs[1], 1]
    size = extents(CODECS)
    size = np.where(kept, size[0, codecs[0]] + size[1, codecs[1]], 0)
    mean = sum(hits(share, int(c)) / whole for c, whole in COST["rounds"].items())
    density = np.where(kept, mean * read[1] / np.maximum(size, 1), -1)
    density[np.isin(codecs[0], [CODECS.index(c) for c in COST["pinned"]])] = np.inf
    density = density.ravel()
    order = np.argsort(-density, kind="stable")
    primary = np.zeros(kept.size, bool)
    primary[order] = np.cumsum(size.ravel()[order]) <= COST["primary_bytes"]
    sides = [primary.reshape(kept.shape) & kept, ~primary.reshape(kept.shape) & kept]
    used = np.array(
        [[((codecs == c) & side).any(2).sum(0) for c in range(len(CODECS))] for side in sides]
    )
    launches = used.sum(1) * np.array(COST["launch"])[:, None]
    launches[1] += COST["mixed"] * ((used[1] > 0).sum(0) > 1)
    out = []
    for columns in map(int, COST["rounds"]):
        h = hits(share, columns)
        first, second = ((h * read[k] * sides[k]).sum(1) for k in (0, 1))
        first += COST["fixed"][0] + launches[0]
        second = second / 2 + COST["fixed"][1] + columns * COST["link"] + launches[1]
        out.append(float(np.maximum(first, second).sum()))
    return out


def speed(pack, changes, share):
    """Modelled change of whole decode speed against 03u4n, for each round size."""
    today = round_times(pack, {}, share)
    return [
        whole / (whole + t - t0) - 1
        for t, t0, whole in zip(
            round_times(pack, changes, share), today, COST["rounds"].values(), strict=True
        )
    ]


def sweeps(directories):
    """The finished sweeps of the collections; an entry may also name one sweep."""
    for directory in directories:
        yield from (
            [directory]
            if directory.name.startswith("sweep-")
            else sorted(directory.glob("sweep-*"))
        )


def complete(directories):
    """The collected workloads of which every planned row is there.

    A sweep holds whole tasks, so an unfinished collection has a few of a workload's tasks. That is too
    little to replace the v4 routes with, or to give the workload a say.
    """
    found, planned = Counter(), Counter()
    for root in {sweep.parent for sweep in sweeps(directories)}:
        corpus = root.parent / "panel/corpus"
        manifest = read_json(corpus / "manifest.json")
        for session in manifest["sessions"]:
            labels = np.bincount(np.fromfile(corpus / session["labels"], np.uint8))
            # A label past the classes marks a row that is not counted.
            planned.update(dict(zip(manifest["classes"], labels.tolist(), strict=False)))
    for sweep in sweeps(directories):
        saved = np.load(sweep / f"layer-{DECODER:02d}.npz")
        for name, counts in zip(saved["classes"].tolist(), saved["counts"], strict=True):
            found[name] += int(counts.sum()) // 6
    short = {name.split("/")[0] for name, rows in planned.items() if found[name] != rows}
    return {name.split("/")[0] for name in planned} - short


def all_shares(directories, boost):
    """The v4 workloads and the completely collected ones, which replace a v4 workload of the same name."""
    whole = complete(directories)
    new = new_shares(directories, boost)
    return v4_shares() | {name: halves for name, halves in new.items() if name in whole}


def control_parts(control, start):
    """How the control share is split over what was measured; both arguments say whether it was."""
    if control and start:
        return 1 - START_PART, START_PART
    return float(control), float(start and not control)


def new_shares(directories, boost=CONTROL_SHARE):
    """Shares of the workloads that collect.py measured, one for each half of the tasks. Turn control
    gets `boost` of a layer; without a boost its rows count like other reply rows."""
    mass = defaultdict(lambda: np.zeros((LAYERS, N)))
    rows = Counter()
    for sweep in sweeps(directories):
        for layer in range(LAYERS):
            saved = np.load(sweep / f"layer-{layer:02d}.npz")
            for name, values, counts in zip(
                saved["classes"].tolist(), saved["mass"], saved["counts"], strict=True
            ):
                mass[name][layer] += values
                if layer == DECODER:
                    rows[name] += int(counts.sum()) // 6
    shares = {}
    for workload in sorted({name.split("/")[0] for name in mass}):
        halves = []
        for half in "AB":
            total = {k: mass.get(f"{workload}/{k}/{half}", np.zeros((LAYERS, N))) for k in KINDS}
            measured = {k: rows[f"{workload}/{k}/{half}"] for k in KINDS}
            reply = sum(total[k] for k in REPLY_KINDS if not (boost and k == "control"))
            share = served(total["context"] + total["first"] + total["tail"], reply)
            if boost:
                measures = [np.zeros((LAYERS, N)) + total[k] for k in ("control", "start")]
                parts = control_parts(*(bool(x.any()) for x in measures))
                share *= 1 - boost * sum(parts)
                for part, x in zip(parts, measures, strict=True):
                    if part:
                        share += boost * part * x / x.sum(1, keepdims=True)
            if sum(measured[k] for k in REPLY_KINDS) < MIN_REPLY_ROWS:
                share[DECODER:] = np.nan
            halves.append(share)
        shares[workload] = halves
    return shares


def combine(shares, weights, reduce):
    """Weighted value of each expert. A layer uses only the weighted workloads measured there."""
    total, used = np.zeros((LAYERS, N)), np.zeros((LAYERS, 1))
    for name in sorted(weights.keys() & shares.keys()):
        value = reduce(*shares[name])
        known = ~np.isnan(value).any(1, keepdims=True)
        total += np.where(known, weights[name] * np.nan_to_num(value), 0)
        used += known * weights[name]
    return total / used


def missed(kept, share):
    by_layer = (share * ~kept).sum(1) * 100
    return [float(np.nanmean(part)) if np.isfinite(part).any() else None
            for part in (by_layer, by_layer[:DECODER], by_layer[DECODER:])]  # fmt: skip


def swap(pack, enter, leave, free, budget):
    """Replace the least valuable freeable bytes by the most valuable removed experts."""
    kept, cost = pack.kept.copy(), pack.bytes
    out = sorted((leave[at] / cost[at[0]], at) for at in map(tuple, np.argwhere(kept & free)))
    entries = sorted(
        ((enter[at] / cost[at[0]], at) for at in map(tuple, np.argwhere(~kept))), reverse=True
    )
    done = 0
    for _, (layer, expert) in entries:
        if kept[layer].sum() >= MAX_WIDTH:
            continue
        stop, room = done, budget
        while room < cost[layer] and stop < len(out):
            room += cost[out[stop][1][0]]
            stop += 1
        loss = sum(value * cost[at[0]] for value, at in out[done:stop])
        if room < cost[layer] or enter[layer, expert] <= loss:
            break
        for _, at in out[done:stop]:
            kept[at] = False
        kept[layer, expert] = True
        budget, done = room - cost[layer], stop
    return kept


def names(selected):
    return [f"{layer}:{expert}" for layer, expert in np.argwhere(selected).tolist()]


def levers(pack, shares, weights):
    """The candidate keep lists: swaps at equal bytes, and additions that lower precision funds."""
    enter, leave = combine(shares, weights, np.minimum), combine(shares, weights, np.maximum)
    compressed = pack.kept & ~pack.native
    for layer, expert in LOOP_PROTECTED:
        compressed[layer, expert] = False
    kinds, none = pack.classes(), np.zeros_like(pack.kept)
    freed = NATIVE_BYTES - XS_BYTES
    return {
        "swap-extras": swap(pack, enter, leave, compressed & ~pack.core, SPARE_BYTES),
        "swap-any": swap(pack, enter, leave, compressed, SPARE_BYTES),
        "fund-turn": swap(pack, enter, leave, none, SPARE_BYTES + freed * len(kinds["turn"])),
        "fund-all": swap(pack, enter, leave, none, SPARE_BYTES + freed * int(pack.native.sum())),
    }


def show(value):
    return "   -  " if value is None else f"{value:6.2f}"


def report(pack, shares, weights):
    print("source-precision records:", {k: len(v) for k, v in pack.classes().items()})
    lists = {"03u4n": pack.kept} | levers(pack, shares, weights)
    print("missed router share, % (all / layers 0-19 / layers 20-39), both halves")
    for name, kept in lists.items():
        moved = f"+{(kept & ~pack.kept).sum()} -{(pack.kept & ~kept).sum()}"
        core = (pack.core & pack.kept & ~kept).sum()
        cells = [
            f"{w} " + "".join(show(v) for v in missed(kept, np.nanmean(halves, axis=0)))
            for w, halves in shares.items()
        ]
        print(f"{name:12s} {moved:>11s} core -{core:<4d}", " | ".join(cells))
    if set(shares) == {"code", "dec"}:
        held_out(pack, shares, weights)
        slope()


def held_out(pack, shares, weights):
    print("select on one half, read on the other (mean of both directions), missed %")
    totals = defaultdict(lambda: np.zeros(3))
    for fit, test in ((0, 1), (1, 0)):
        one = {w: [h[fit], h[fit]] for w, h in shares.items()}
        for name, kept in ({"03u4n": pack.kept} | levers(pack, one, weights)).items():
            for w, halves in shares.items():
                totals[name, w] += np.array(missed(kept, halves[test])) / 2
    for (name, w), value in totals.items():
        print(f"  {name:12s} {w:5s}", "".join(show(v) for v in value))


def slope():
    """Archived pruning-only KL of the v4 keep lists against their missed share."""
    print("archived keep lists: missed % on served rows, pruning KL")
    shares = v4_shares()
    study = Path("/mnt/mediapool/jared_things/local_llm/deepseek-1214-study/results/summaries")
    for w, view in (("code", "work"), ("dec", "decomp")):
        saved = read_json(study / f"v4-candidates-{view}-main.json")
        for arm, roles in saved.items():
            keep = read_json(V4 / "v4-candidates/keeps" / arm)["kept_experts"]
            kept = mask(keep[str(i)] for i in range(LAYERS))
            miss = missed(kept, np.mean(shares[w], axis=0))
            entry = roles["assistant_generated"]
            print(f"  {w:5s} {arm:18s} {show(miss[0])}  KL {entry['candidate_kl']:.4f}"
                  f"  (cal1 {entry['baseline_kl']:.4f})")  # fmt: skip


def donor_entry(entry):
    name, _, directory = entry.partition("=")
    return name, {"dir": directory, "ids": str(Path(directory) / "ids.json")}


def demotions(pack, donor=None):
    """Every group once as a whole. The largest untested one also by plane."""
    kinds = pack.classes()
    name, entry = donor or (
        "xs",
        {"dir": str(PACK / "step2/iq2-control"), "ids": str(PACK / "step1/native.json")},
    )

    def lower(variant, *groups):
        return {"donor": {f"{a}:{b}": variant for g in groups for a, b in sorted(kinds[g])}}

    return {
        "donors": {name: entry},
        "arms": {
            f"turn-{name}": lower(name, "turn"),
            f"turn-{name}-down": lower(f"{name}:down", "turn"),
            f"other-{name}": lower(name, "extreme", "bos", "clipped"),
            f"super-{name}": lower(name, "super", "measured"),
        },
    }


def mix(pack, shares, weights, count, keep_core=False):
    """Raise `count` compressed experts to 3 bits and drop the least used ones to pay for them.

    The 171 source-precision records that are not proven go to 3 bits first; what they free is spent
    here too. An expert is raised by the squared error it saves per byte, dropped by its share.
    """
    enter, leave = combine(shares, weights, np.minimum), combine(shares, weights, np.maximum)
    kinds = pack.classes()
    lowered = np.zeros_like(pack.kept)
    for kind in ("turn", "extreme", "bos", "clipped"):
        for record in kinds[kind]:
            lowered[record] = True
    compressed = pack.kept & ~pack.native
    saved = enter * (pack.error - 3 * ERROR["mxb3"])[:, None] / (BOOK_BYTES - pack.bytes)[:, None]
    order = np.argsort(-np.where(compressed, saved, -1), axis=None)[:count]
    raised = np.zeros_like(pack.kept)
    raised.flat[order] = True
    extra = np.where(raised, (BOOK_BYTES - pack.bytes)[:, None], 0).sum()
    budget = SPARE_BYTES + int(lowered.sum()) * (NATIVE_BYTES - BOOK_BYTES) - extra
    removable = compressed & ~raised & ~(pack.core & keep_core)
    for layer, expert in LOOP_PROTECTED:
        removable[layer, expert] = False
    dropped = np.zeros_like(pack.kept)
    for at in np.argsort(np.where(removable, leave / pack.bytes[:, None], np.inf), axis=None):
        if budget >= 0:
            break
        if not removable.flat[at]:
            raise ValueError("the byte budget cannot be met")
        dropped.flat[at] = True
        budget += pack.bytes[at // N]
    return raised, lowered, dropped


def mixes(pack, shares, weights):
    arms = {}
    for count in (0, *MIX):
        raised, lowered, dropped = mix(pack, shares, weights, count)
        arms[f"book-{count}"] = {
            "donor": dict.fromkeys(names(raised | lowered), "mxb3"),
            "drop": names(dropped),
        }
        kept = pack.kept & ~dropped
        damage = pack.error[:, None] * (kept & ~pack.native & ~raised)
        damage = damage + 3 * ERROR["mxb3"] * (raised | lowered)
        print(f"book-{count}: {int((raised | lowered).sum())} at 3 bits, {int(kept.sum())} kept,",
              f"{int(kept.sum(1).min())}-{int(kept.sum(1).max())} a layer")  # fmt: skip
        for name in shares:
            share = np.nanmean(shares[name], axis=0)
            left = np.nanmean((share * damage).sum(1) / 3)
            print(f"  {name:7s} missed {np.nanmean((share * ~kept).sum(1)) * 100:5.2f}%",
                  f"  mean weight error {left:.4f}")  # fmt: skip
    # The price of the removals alone, at the widest swap that is likely to be chosen.
    arms[f"drop-{MIX[1]}"] = {"drop": arms[f"book-{MIX[1]}"]["drop"]}
    return {"donors": {}, "weights": weights, "arms": arms}


def planes(pack, shares, weights):
    """The bytes of book-1000 spent on one plane pair: half as many again gates, or three times as
    many down planes. The removals and the lowered records are those of book-1000."""
    _, lowered, dropped = mix(pack, shares, weights, MIX[0])
    arms = {}
    for plane, count in (("gate_up", MIX[0] * 3 // 2), ("down", MIX[0] * 3)):
        raised, _, _ = mix(pack, shares, weights, count)
        arms[f"{plane}-{count}"] = {
            "donor": dict.fromkeys(names(raised & ~dropped), f"mxb3:{plane}")
            | dict.fromkeys(names(lowered), "mxb3"),
            "drop": names(dropped),
        }
    return {"donors": {}, "weights": weights, "arms": arms}


def within_speed(pack, limit, share, build):
    """`build(time_price)` at the lowest price that loses at most `limit` of decode speed, by the model."""

    def fits(price):
        with contextlib.redirect_stdout(io.StringIO()):
            return min(speed(pack, build(price), share)) >= -limit

    if fits(0.0):
        return build(0.0)
    low, high = 0.0, 2.0
    while not fits(high):  # Too high a price widens a layer past the limit, and `build` raises.
        low, high = high, 1.4 * high
    for _ in range(8):
        middle = (low + high) / 2
        low, high = (low, middle) if fits(middle) else (middle, high)
    print(f"  price of time {high:.3f}")
    return build(high)


def most_turn(pack, coding, low, high, build):
    """The highest weight of turn control, in steps of 0.05 from `low` to `high`, whose list misses no more of the
    coding router share than 03u4n does. `low` if none does. `coding` has the shares of the new rows and of the v4 ones,
    which count alike: each set favours the lists that were chosen on it."""
    share = np.mean([np.nanmean(halves, axis=0) for halves in coding], axis=0)
    limit = (share * ~pack.kept).sum(1).mean()

    def fits(turn):
        with contextlib.redirect_stdout(io.StringIO()):
            kept = layout(pack, build(turn))[0] >= 0
        return (share * ~kept).sum(1).mean() <= limit

    first, last = 0, round((high - low) / 0.05)
    while first < last:
        middle = (first + last + 1) // 2
        first, last = (middle, last) if fits(low + 0.05 * middle) else (first, middle - 1)
    turn = round(low + 0.05 * first, 2)
    print(
        f"  turn weight {turn:.2f}, the highest up to {high:.2f} within {limit:.2%} missed on coding"
    )
    return turn


def worse(pack, changes):
    """The planes [gate and up, down] that a list stores in a codec with more error than 03u4n does. The 171
    experts that go from source precision to 3 bits are not among them."""
    error = plane_errors(CODECS)
    now, new = layout(pack, {}), layout(pack, changes)
    more = by_plane(error, new) > by_plane(error, now)
    return (now >= 0) & (new >= 0) & more & ~pack.native


def worse_share(pack, changes, share):
    """Router share on experts that a list stores with more weight error than 03u4n does."""
    error = plane_errors(CODECS)
    mean = [
        2 * error[0][codes[0]] + error[1][codes[1]]
        for codes in (layout(pack, {}), layout(pack, changes))
    ]
    both = pack.kept & (layout(pack, changes)[0] >= 0) & ~pack.native
    lower = both & (mean[1] > mean[0])
    return lower, float((np.nanmean(share, axis=0) * lower).sum(1).mean())


def final(pack, shares, weights, drop_error, gate_factor, core="free", reads=None, limit=None,
          no_worse=(), worse_limit=None):  # fmt: skip
    """`allocate`, losing at most `limit` of 03u4n's modelled decode speed if one is given.

    No plane in the layers `no_worse` gets a worse codec than 03u4n's. With `worse_limit`, neither does more than that
    part of the coding router share in all layers together; a rising charge on such planes gets there.
    """

    def within(charge):
        def build(time_price):
            return allocate(pack, shares, weights, drop_error, gate_factor, core, reads, time_price,
                            no_worse, charge)  # fmt: skip

        return build(0.0) if limit is None else within_speed(pack, limit, reads, build)

    if worse_limit is None:
        return within(0.0)

    def fits(charge):
        with contextlib.redirect_stdout(io.StringIO()):
            return worse_share(pack, within(charge), shares["code"])[1] <= worse_limit

    if fits(0.0):
        return within(0.0)
    low, high = 0.0, 0.02
    while not fits(high):
        low, high = high, 2 * high
        if high > 10:
            raise ValueError("the limit on worse codecs cannot be met")
    for _ in range(6):
        middle = (low + high) / 2
        low, high = (low, middle) if fits(middle) else (middle, high)
    print(f"  charge for a worse codec {high:.4f}")
    return within(high)


def allocate(pack, shares, weights, drop_error, gate_factor, core, reads, time_price,
             no_worse=(), charge=0.0):  # fmt: skip
    """Choose removal or a codec per plane for all 384 experts at the pack's byte total.

    Damage is an expert's share times its weight error, twice for gate and up; a removed expert
    counts as `drop_error` on all three planes. Both that and `gate_factor`, the extra harm of an
    error in gate and up, come from the mix and plane tests. For a price per byte every expert takes
    its cheapest option, and the price is the one that fills the pack.

    `time_price` also charges for the time of a decode round, `reads` being the router share on its rows: the
    read of each plane, the 5090 bytes of the experts it holds, and the launches of every codec that a
    layer uses. The traffic of a removed expert is charged as reads of iq2_xs on the 5090. `charge` is weight error
    added to a plane whose codec is worse than 03u4n's.
    """
    share = combine(shares, weights, lambda a, b: (a + b) / 2)
    kinds = pack.classes()
    fixed = np.zeros_like(pack.kept)
    for record in kinds["super"] + kinds["measured"]:
        fixed[record] = True
    budget = float((pack.bytes[:, None] * (pack.kept & ~pack.native)).sum())
    budget += float(NATIVE_BYTES) * int((pack.native & ~fixed).sum()) + SPARE_BYTES
    if pack.total:
        budget = pack.total - float(NATIVE_BYTES) * int(fixed.sum())
    codecs = [c for c in ERROR if c in pack.codecs]
    dearer, leaving = 1.0, 1.0  # What a change against the earlier list makes a choice cost.
    if pack.before:
        old = layout(pack, pack.before)
        same = old[..., None] == np.array([CODECS.index(c) for c in codecs])
        dearer = np.where(same, 1, 1 + pack.stay)
        leaving = np.where(old[0] >= 0, 1 + pack.stay, 1)
    error = plane_errors(codecs)
    size = extents(codecs)
    # Codecs that the rule for cal1's experts forbids, by plane pair.
    barred = np.zeros((2, LAYERS, N, len(codecs)), bool)
    if core in ("default", "frozen"):
        for layer, pair in pack.pairs.items():
            for plane, codec in enumerate(pair):
                allowed = {codec, "mxb3"} if core == "default" else {codec}
                barred[plane, layer, pack.core[layer]] = [c not in allowed for c in codecs]

    today = layout(pack, {})
    held = pack.kept & ~pack.native
    now = np.where(held, by_plane(plane_errors(CODECS), today), np.inf)
    lower = error[:, None, None] > now[..., None]  # [plane, layer, expert, codec]
    for layer in no_worse:
        barred[:, layer] |= lower[:, layer]

    # The other records that 03u4n keeps at source precision protect turn control and rare extremes.
    # Router share understates them, so they stay, at 3 bits and no lower.
    protected = pack.native & ~fixed
    must = pack.core if core != "free" else np.zeros_like(fixed)
    barred[:, protected] = [c != "mxb3" for c in codecs]

    # A plane's time, as the part of a round it takes, with the three GPUs weighted alike. The experts that
    # the 5090 holds also pay for their bytes: at the last one that fits, both places cost the same.
    clock = np.zeros((2, LAYERS, N, len(codecs)))
    launch, moved = 0.0, np.zeros((LAYERS, N))
    if time_price:
        busy = sum(hits(reads, int(c)) / whole for c, whole in COST["rounds"].items()) / 2
        cost = {g: np.array([COST[g][c] for c in codecs]).T / 3 for g in ("primary", "helper")}
        xs = codecs.index("iq2_xs")
        order = np.sort(busy, axis=None)[::-1]
        last = order[int(COST["primary_bytes"] / (3 * PLANE_SEGMENTS * SEGMENT["iq2_xs"]))]
        byte = last * (cost["helper"] - cost["primary"])[:, xs].sum() / size[:, xs].sum()
        for plane in (0, 1):
            held = busy[..., None] * cost["primary"][plane] + byte * size[plane]
            clock[plane] = np.where(
                (busy >= last)[..., None], held, busy[..., None] * cost["helper"][plane]
            )
        moved = time_price * busy * cost["primary"][:, xs].sum()
        whole = np.mean([1 / x for x in COST["rounds"].values()])
        launch = time_price * whole * 2 * (COST["launch"][0] + 2 * COST["launch"][1]) / 3
    # Codec sets that a layer may use; mxb3 always, for the protected records.
    sets = [
        [codecs.index(c) for c in (*low, "mxb3")]
        for n in reversed(range(len(codecs)))
        for low in itertools.combinations([c for c in codecs if c != "mxb3"], n)
    ]

    def choose(price):
        planes_cost = []
        for plane, factor in enumerate((2 * gate_factor, 1)):
            damage = error[plane] + charge * lower[plane]
            options = share[..., None] * factor * damage + price * size[plane]
            options = (options + time_price * clock[plane]) * (
                dearer if pack.before is None else dearer[plane]
            )
            planes_cost.append(np.where(barred[plane], np.inf, options))
        gone = (share * drop_error * (2 * gate_factor + 1) + moved) * leaving
        totals = []
        for members in sets:
            cost = sum(options[..., members].min(-1) for options in planes_cost)
            floor = np.where(protected | (must & ~fixed), cost, np.minimum(cost, gone))
            totals.append(np.where(fixed, 0, floor).sum(1) + launch * len(members))
        chosen = np.argmin(totals, axis=0)
        closed = np.ones((LAYERS, 1, len(codecs)), bool)
        for layer, pick in enumerate(chosen):
            closed[layer, 0, sets[pick]] = False
        cost, spent, picks = 0, 0, []
        for priced, planes in zip(planes_cost, size, strict=True):
            options = np.where(closed, np.inf, priced)
            picks.append(options.argmin(-1))
            cost = cost + options.min(-1)
            spent = spent + planes[picks[-1]]
        keep = (cost < gone) & ~fixed
        for record in LOOP_PROTECTED:
            keep[record] = True
        keep |= must & ~fixed
        keep |= protected
        return keep, picks, float((spent * keep).sum())

    low, high = 0.0, 1e-6  # Damage for a byte; most experts are worth less than 1e-9.
    for _ in range(45):
        middle = (low + high) / 2
        low, high = (middle, high) if choose(middle)[2] > budget else (low, middle)
    keep, picks, spent = choose(high)
    if spent > budget:
        raise ValueError("the kept experts do not fit the byte total")
    kept = keep | fixed
    if kept.sum(1).max() > MAX_WIDTH:
        raise ValueError("a layer is wider than the router allows")
    pairs = {}
    table = Counter()
    for layer, expert in np.argwhere(keep).tolist():
        pair = [codecs[pick[layer, expert]] for pick in picks]
        pairs[f"{layer}:{expert}"] = pair
        table["+".join(pair)] += 1
    print(f"{int(kept.sum())} kept ({int((kept & ~pack.kept).sum())} new,",
          f"{int((pack.kept & ~kept).sum())} removed), {spent / budget:.2%} of the bytes")  # fmt: skip
    raised = keep & (picks[0] == codecs.index("mxb3")) & (picks[1] == codecs.index("mxb3"))
    print(f"  of cal1's {int(pack.core.sum())} experts: {int((pack.core & ~kept).sum())} removed,",
          f"{int((pack.core & raised).sum())} at 3 bits; others at 3 bits {int((raised & ~pack.core).sum())}")  # fmt: skip
    print("  gate/up+down:", dict(table.most_common()), f"mxfp4: {int(fixed.sum())}")
    damage = (2 * error[0][picks[0]] + error[1][picks[1]]) * keep / 3
    for name in shares:
        x = np.nanmean(shares[name], axis=0)
        print(f"  {name:7s} missed {np.nanmean((x * ~kept).sum(1)) * 100:5.2f}%",
              f"  mean weight error {np.nanmean((x * damage).sum(1)):.4f}")  # fmt: skip
    return {
        "mxfp4": names(fixed),
        "codecs": pairs,
        "weights": weights,
        "drop_error": drop_error,
        "gate_factor": gate_factor,
        "core": core,
        "no_worse": list(no_worse),
    }


def turn_mass(directories):
    """Router weight of thinking-off turn control by workload, kind and half; `turn start` rows are a
    kind of their own only where they were collected apart."""
    mass = defaultdict(lambda: np.zeros((LAYERS, N)))
    for sweep in sweeps(directories):
        for layer in range(LAYERS):
            saved = np.load(sweep / f"layer-{layer:02d}.npz")
            for name, values in zip(saved["classes"].tolist(), saved["mass"], strict=True):
                workload, kind, half = name.split("/")
                if workload in ("off", "offdec") and kind in ("control", "start"):
                    mass[workload, kind, half][layer] += values
    return mass


def turn_shares(directories):
    """One workload from all of it. Decompiling and other tool use count alike, whatever their rows."""
    mass, halves = turn_mass(directories), []
    for half in "AB":
        cells = [x / x.sum(1, keepdims=True) for (_, _, h), x in mass.items() if h == half]
        if not cells:
            raise ValueError("no thinking-off turn control in these collections")
        halves.append(np.mean(cells, axis=0))
    return halves


def precision(pack, changes):
    """0 removed, 1 at 1-2 bits, 2 at 3 bits or better, for a list or a test arm."""
    level = np.zeros_like(pack.kept, int)
    if "codecs" in changes:
        for record in changes["mxfp4"]:
            level[tuple(map(int, record.split(":")))] = 2
        for record, pair in changes["codecs"].items():
            level[tuple(map(int, record.split(":")))] = 1 + (tuple(pair) == ("mxb3", "mxb3"))
        return level
    level[pack.kept] = 1
    level[pack.native] = 2
    for record in changes.get("donor", {}):
        level[tuple(map(int, record.split(":")))] = 2
    for record in changes.get("drop", ()):
        level[tuple(map(int, record.split(":")))] = 0
    return level


def cover(pack, files, directories, shares, reads, gate_factor=1.0):
    whole = all_shares(directories, 0)
    mass = turn_mass(directories)
    groups = {}
    for (workload, kind, _), values in sorted(mass.items()):
        groups[f"{workload} {kind}"] = groups.get(f"{workload} {kind}", 0) + values
    lists = {"03u4n": {}}
    for path in files:
        found = read_json(path)
        if "codecs" in found:
            lists[path.stem] = found
        else:
            lists |= {
                a: c
                for a, c in found["arms"].items()
                if set(c.get("donor", {}).values()) <= {"mxb3"}
            }
    print("share of the router weight at 3 bits or better / at 1-2 bits / removed, in %")
    print(
        f"{'':20s}",
        "  ".join(f"{g:>18s}" for g in groups),
        "  coding missed: v4 rows / new rows / mean; recent private chats",
    )
    coding = [np.nanmean(v["code"], axis=0) for v in (shares, whole)]
    coding.append(np.mean(coding, axis=0))
    if "work" in whole:  # Neither 03u4n nor a new list was chosen on these rows.
        coding.append(np.nanmean(whole["work"], axis=0))
    for name, changes in lists.items():
        level = precision(pack, changes)
        for part, layers in (
            ("", slice(None)),
            ("  layers 0-19", slice(DECODER)),
            ("  layers 20-39", slice(DECODER, None)),
        ):
            cells = []
            for values in groups.values():
                share = (values / values.sum(1, keepdims=True))[layers]
                cells.append(
                    " / ".join(
                        f"{(share * (level[layers] == k)).sum(1).mean() * 100:4.1f}"
                        for k in (2, 1, 0)
                    )
                )
            gone = " / ".join(f"{(x * (level == 0)).sum(1).mean():.2%}" for x in coding)
            tail = "" if part else f"  {gone}"
            print(f"{(part or name):20s}", "  ".join(f"{c:>18s}" for c in cells), tail)
    print(
        "\nmodelled expert time of a round of",
        " / ".join(COST["rounds"]),
        "tokens, and whole decode speed",
    )
    for name, changes in lists.items():
        if not changes or "codecs" in changes:  # An arm's experts are not in the pack's codecs.
            times = " / ".join(f"{t / 1e3:5.2f}" for t in round_times(pack, changes, reads))
            print(
                f"{name:20s} {times} ms",
                " / ".join(f"{x:+6.1%}" for x in speed(pack, changes, reads)),
            )
    print("\nweight error, removed experts not counted")
    print(
        f"{'':20s}",
        "  ".join(f"{g:>7s}" for g in whole),
        "  experts in a worse codec, coding share on them",
    )
    error = plane_errors(CODECS)
    for name, changes in lists.items():
        if changes and "codecs" not in changes:
            continue
        codes = layout(pack, changes)
        damage = 2 * gate_factor * error[0][codes[0]] + error[1][codes[1]]
        damage = np.where(codes[0] < 0, 0, damage / (2 * gate_factor + 1))
        lower, share = worse_share(pack, changes, shares["code"])
        cells = [
            f"{np.nanmean((np.nanmean(v, axis=0) * damage).sum(1)):7.4f}" for v in whole.values()
        ]
        print(f"{name:20s}", "  ".join(cells), f"  {int(lower.sum()):5d} {share:6.1%}")
    print("\nmissed share of all served rows, all layers / 0-19 / 20-39, in %")
    print(f"{'':20s}", "  ".join(f"{g:>18s}" for g in whole))
    for name, changes in lists.items():
        gone = precision(pack, changes) == 0
        cells = [" / ".join("   -" if x is None else f"{x:4.1f}" for x in missed(~gone, np.nanmean(v, axis=0)))
                 for v in whole.values()]  # fmt: skip
        print(f"{name:20s}", "  ".join(f"{c:>18s}" for c in cells))


def ladder(pack, shares, weights, gate_factor, core, out, reads, limit=None, no_worse=()):
    """Lists for PRICES, and for each the coding damage and the price at which it equals 03u4n's.

    Damage is weight error + price * missed share. A list is better than 03u4n on coding, by this model,
    as long as the measured price stays below its break-even price.
    """
    out.mkdir(exist_ok=True)
    today = {
        name: arm_costs(pack, halves, {"arms": {}})["packed"] for name, halves in shares.items()
    }

    def show(label, kept, raised, time, costs, even):
        cells = (f"{costs[n][1]:7.2%} {costs[n][0]:.4f}" for n in shares)
        print(f"{label:7s} {kept:5d} {raised:5d} {time:+7.1%}  ", "   ".join(cells), f"  {even}")

    print("price    kept  mxb3   speed  ", "   ".join(f"{n + ' missed, error':>14s}" for n in shares),
          "  coding breaks even at")  # fmt: skip
    show("03u4n", int(pack.kept.sum()), 0, 0, today, "")
    for price in PRICES:
        with contextlib.redirect_stdout(io.StringIO()):
            plan = final(pack, shares, weights, price, gate_factor, core, reads, limit, no_worse)
        (out / f"price-{price:.2f}.json").write_text(list_text(plan))
        kept, damage = np.zeros_like(pack.kept), np.zeros((LAYERS, N))
        for record in plan["mxfp4"]:
            kept[tuple(map(int, record.split(":")))] = True
        for record, (gate, down) in plan["codecs"].items():
            at = tuple(map(int, record.split(":")))
            kept[at], damage[at] = True, (2 * plane_error(gate)[0] + plane_error(down)[1]) / 3
        costs = {}
        for name, halves in shares.items():
            share = np.nanmean(halves, axis=0)
            costs[name] = (
                float(np.nanmean((share * damage).sum(1))),
                float(np.nanmean((share * ~kept).sum(1))),
            )
        less, more = today["code"][0] - costs["code"][0], costs["code"][1] - today["code"][1]
        raised = sum(pair == ("mxb3", "mxb3") for pair in map(tuple, plan["codecs"].values()))
        show(
            f"{price:.2f}",
            int(kept.sum()),
            raised,
            min(speed(pack, plan, reads)),
            costs,
            f"{less / more:.1f}" if more > 0 else "never",
        )


def list_text(plan):
    """One line a layer, so that two lists can be compared as text."""
    lines = []
    for layer in range(LAYERS):
        own = {r: p for r, p in plan["codecs"].items() if r.startswith(f"{layer}:")}
        lines.append(json.dumps(own)[1:-1])
    head = json.dumps({k: v for k, v in plan.items() if k != "codecs"}, indent=1)[:-2]
    return head + ',\n "codecs": {\n' + ",\n".join(x for x in lines if x) + "\n}\n}\n"


def arm_costs(pack, halves, spec):
    """Usage-weighted weight error and missed share of `packed` and of every mix, for one workload."""
    share, out = np.nanmean(halves, axis=0), {}
    for arm, changes in {"packed": {}, **spec["arms"]}.items():
        donors = changes.get("donor", {})
        if arm != "packed" and set(donors.values()) - {"mxb3"}:
            continue
        kept = pack.kept.copy()
        error = np.where(pack.native, 0, pack.error[:, None] / 3)
        for record in changes.get("drop", ()):
            kept[tuple(map(int, record.split(":")))] = False
        for record in donors:
            error[tuple(map(int, record.split(":")))] = ERROR["mxb3"]
        out[arm] = (
            float(np.nanmean((share * kept * error).sum(1))),
            float(np.nanmean((share * ~kept).sum(1))),
        )
    return out


def removal_price(costs, kl):
    """Fit KL = level + a * weight error + b * missed share; returns b / a and the residuals."""
    names_ = [a for a in costs if a in kl]
    x = np.array([[*costs[a], 1] for a in names_])
    y = np.array([kl[a] for a in names_])
    if len(names_) < 4 or np.linalg.matrix_rank(x) < 3:
        raise ValueError("the price needs `packed` and three mixes")
    (error, missed, _), *_ = np.linalg.lstsq(x, y, rcond=None)
    fitted = x @ np.linalg.lstsq(x, y, rcond=None)[0]
    return missed / error, dict(zip(names_, (y - fitted).tolist(), strict=True)), (error, missed)


def price(pack, shares, spec, results):
    import readout  # It imports this module.

    rows, _ = readout.load(results)
    for workload in ("code", "dec"):
        if workload not in rows:
            continue
        groups = list(rows[workload].values())
        if len(groups) < readout.MIN_GROUPS:
            size = readout.BLOCK
            groups = [g[at : at + size] for g in groups for at in range(0, len(g), size)]
        costs = arm_costs(pack, shares[workload], spec)
        costs = {a: c for a, c in costs.items() if a in groups[0][0]}
        sums = np.array([[sum(r[a]["kl_full"] for r in g) for a in costs] for g in groups])
        size = np.array([len(g) for g in groups])

        def fit(picked, sums=sums, size=size, costs=costs):
            kl = sums[picked].sum(0) / size[picked].sum()
            return removal_price(costs, dict(zip(costs, kl.tolist(), strict=True)))

        ratio, residual, (error, missed) = fit(np.arange(len(groups)))
        draws = np.random.default_rng(0).integers(len(groups), size=(2000, len(groups)))
        slopes = np.array([fit(d)[2] for d in draws])
        # A draw without a gain from precision puts no upper limit on the price of a removal.
        ratios = np.where(slopes[:, 0] > 0, slopes[:, 1] / np.abs(slopes[:, 0]), np.inf)
        low, high = np.percentile(ratios, [5, 95], method="nearest")
        print(f"{workload}: --drop-error {ratio:.2f}, 90% range {low:.2f} to {high:.2f}",
              f"over {len(groups)} groups or blocks; KL per unit of weight error {error:.3f},",
              f"per point missed {missed / 100:.4f}; residuals",
              {a: round(v, 4) for a, v in residual.items()})  # fmt: skip


def plane_costs(pack, halves, arms):
    """[error of gate and up, error of down, missed] of `packed` and of every arm, as `allocate` adds them up at
    a gate factor of 1: usage-weighted, two thirds and one third of the weight error."""
    share, out = np.nanmean(halves, axis=0), {}
    for arm, changes in {"packed": {}, **arms}.items():
        kept, error = pack.kept.copy(), np.zeros((2, LAYERS, N))
        for layer, pair in pack.pairs.items():
            error[:, layer] = [[plane_error(c)[p]] for p, c in enumerate(pair)]
        error[:, pack.native] = 0
        for record in changes.get("drop", ()):
            kept[tuple(map(int, record.split(":")))] = False
        for record, donor in changes.get("donor", {}).items():
            codec, _, part = donor.partition(":")
            if codec != "mxb3":
                raise ValueError(f"{arm}: the plane factor needs arms with 3-bit donors only")
            for plane, name in enumerate(("gate_up", "down")):
                if part in ("", name):
                    error[(plane, *map(int, record.split(":")))] = ERROR["mxb3"]
        gate, down = (float((share * kept * e).sum(1).mean()) for e in error)
        out[arm] = 2 / 3 * gate, down / 3, float((share * ~kept).sum(1).mean())
    return out


def plane_factor(pack, shares, specs, results):
    """How much more an error in gate and up harms coding than the weight error says, relative to down.

    Fits KL = level + g * error of gate and up + d * error of down + m * missed over all arms that were scored on
    the same coding rows; the factor is g / d. The three arms with the same removals give a second estimate
    that needs no price for a removal.
    """
    import readout  # It imports this module.

    merged = {}
    for directory in results:
        rows, _ = readout.load([directory])
        for name, scores in rows["code"].items():
            old = merged.setdefault(name, [{} for _ in scores])
            for known, new in zip(old, scores, strict=True):
                if known and abs(known["packed"]["kl_full"] - new["packed"]["kl_full"]) > 1e-3:
                    raise ValueError(f"{name}: the runs do not score the same rows")
                known.update(new)
    groups = list(merged.values())
    costs = plane_costs(
        pack, shares["code"], {k: v for spec in specs for k, v in spec["arms"].items()}
    )
    names_ = [a for a in costs if all(a in r for g in groups for r in g)]
    near = [a for a in names_ if a in ("book-1000", "gate_up-1500", "down-3000")]
    if len(names_) < 5 or len(near) < 3:
        raise ValueError("the factor needs `planes` and the price arms on the same coding rows")
    sums = np.array([[sum(r[a]["kl_full"] for r in g) for a in names_] for g in groups])
    size = np.array([len(g) for g in groups])
    full = np.array([[*costs[a], 1] for a in names_])
    local = np.array([[*costs[a][:2], 1] for a in near])

    def fit(picked):
        kl = sums[picked].sum(0) / size[picked].sum()
        every = np.linalg.lstsq(full, kl, rcond=None)[0]
        three = np.linalg.solve(local, kl[[names_.index(a) for a in near]])
        return every, three, kl - full @ every

    (g, d, m, _), three, residual = fit(np.arange(len(groups)))
    draws = np.random.default_rng(0).integers(len(groups), size=(2000, len(groups)))
    slopes = np.array([fit(x)[0][:2] for x in draws])
    # A draw in which better down planes do not help puts no upper limit on the factor.
    ratios = np.where(slopes[:, 1] > 0, slopes[:, 0] / np.abs(slopes[:, 1]), np.inf)
    low, high = np.percentile(ratios, [5, 95], method="nearest")
    factor, second = g / d, three[0] / three[1]
    print(f"KL per unit of error: gate and up {g:.3f}, down {d:.3f}; a point missed {m / 100:.4f};",
          f"{len(groups)} coding groups")  # fmt: skip
    print(
        f"factor {factor:.2f}, 90% range {low:.2f} to {high:.2f}; from the three plane arms alone {second:.2f}"
    )
    print("residuals", {a: round(float(r), 4) for a, r in zip(names_, residual, strict=True)})
    print("rule:", plane_rule(factor, low, high, second, min(g, d, *three[:2])))


def plane_rule(factor, low, high, second, least):
    """The --gate-factor to use, by the rule that the plan fixed before the scores were read."""
    if least <= 0 or low <= 1 <= high or (second > 1) != (factor > 1):
        return 1.0
    return round(float(np.clip(factor, 0.5, 2)), 2)


def reencode(pack, shares, weights, entry, mixes):
    """Every compressed record that the donor directory covers, in whole layers."""
    name, donor = donor_entry(entry)
    have = mask(read_json(donor["ids"]))
    compressed = pack.kept & ~pack.native
    covered = have.any(1)
    if (compressed & ~have)[covered].any():
        raise ValueError(f"{name}: a layer lacks some of the pack's compressed records")
    if not covered.any():
        raise ValueError(f"{name}: no layer is encoded")
    print(f"{int(covered.sum())} layers re-encoded: {np.flatnonzero(covered).tolist()}")
    fresh = compressed & covered[:, None]
    arms = {"reencoded": {"donor": dict.fromkeys(names(fresh), name)}}
    for count in MIX[:2] if mixes else ():
        raised, lowered, dropped = mix(pack, shares, weights, count)
        low_bit = fresh & ~raised & ~dropped
        arms[f"book-{count}-reencoded"] = {
            "donor": dict.fromkeys(names(low_bit), name)
            | dict.fromkeys(names(raised | lowered), "mxb3"),
            "drop": names(dropped),
        }
    return {"donors": {name: donor}, "weights": weights, "null": False, "arms": arms}


def listed(pack, plan, entries):
    """The arm `final`: `plan`'s keep list, with every record in the codec that the plan gives it."""
    donors = dict(map(donor_entry, entries))
    have = {codec: mask(read_json(d["ids"])) for codec, d in donors.items()}
    kept, donor = np.zeros_like(pack.kept), {}
    for record in plan["mxfp4"]:
        kept[tuple(map(int, record.split(":")))] = True
    if (kept & ~pack.native).any():
        raise ValueError("the plan keeps an expert at MXFP4 that 03u4n does not")
    for record, (gate, down) in plan["codecs"].items():
        at = tuple(map(int, record.split(":")))
        for codec in {gate, down} - {"mxb3"}:
            if not (codec in have and have[codec][at]):
                raise ValueError(f"{record}: no {codec} encoding")
        kept[at], donor[record] = True, gate if gate == down else f"{gate}+{down}"
    return {
        "donors": donors,
        "null": False,
        "arms": {
            "final": {
                "add": names(kept & ~pack.kept),
                "drop": names(pack.kept & ~kept),
                "donor": donor,
            }
        },
    }


def raises(pack, plans):
    """Test arms that show what the 3-bit experts of each list do, without encoding anything: they are raised,
    and the experts that the list removes are removed. Its other changes are left out: experts that it adds
    at 1-2 bits stay removed, and the rest keep 03u4n's codecs."""
    arms = {}
    for name, plan in plans.items():
        kept = np.zeros_like(pack.kept)
        for record in (*plan["mxfp4"], *plan["codecs"]):
            kept[tuple(map(int, record.split(":")))] = True
        donor = {r: "mxb3" for r, pair in plan["codecs"].items() if set(pair) == {"mxb3"}}
        raised = np.zeros_like(kept)
        for record in donor:
            raised[tuple(map(int, record.split(":")))] = True
        arms[f"raise-{name}"] = {
            "add": names(raised & ~pack.kept),
            "drop": names(pack.kept & ~kept),
            "donor": donor,
        }
    return {"donors": {}, "null": False, "arms": arms}


def worse_groups(pack, plan):
    """{(gate and up codec, down codec): expert IDs by layer} of the planes that `plan` stores in a worse codec
    than 03u4n; `keep` stands for a plane that is not worse."""
    codes, planes, groups = layout(pack, plan), worse(pack, plan), {}
    for layer, expert in np.argwhere(planes.any(0)).tolist():
        pair = tuple(
            CODECS[codes[p, layer, expert]] if planes[p, layer, expert] else "keep" for p in (0, 1)
        )
        groups.setdefault(pair, [[] for _ in range(LAYERS)])[layer].append(expert)
    return groups


def downgrades(pack, plan, folder, shares):
    """Test arm: 03u4n with only the worse codecs of `plan`. Its other changes are left out.

    `folder` is encode_worse.py's output. It may still lack layers; those stay as they are, and the arm says how
    much of the coding router share it covers.
    """
    share, donors, donor = np.nanmean(shares["code"], axis=0), {}, {}
    total, part, count = 0.0, 0.0, 0
    for (gate, down), layers in worse_groups(pack, plan).items():
        name = f"{gate}_{down}"
        index = folder / name / "ids.json"
        have = read_json(index) if index.exists() else [[] for _ in range(LAYERS)]
        suffix = ":down" if gate == "keep" else ":gate_up" if down == "keep" else ""
        for layer, ids in enumerate(layers):
            total, count = total + share[layer, ids].sum(), count + len(ids)
            if have[layer] == ids:
                part += share[layer, ids].sum()
                donor |= {f"{layer}:{e}": name + suffix for e in ids}
        if any(have):
            donors[name] = {"dir": str(folder / name), "ids": str(index)}
    print(f"{len(donor)} of {count} experts with a worse plane, {part / LAYERS:.1%} of the coding",
          f"router share of {total / LAYERS:.1%}")  # fmt: skip
    return {"donors": donors, "null": False, "arms": {"worse": {"donor": donor}}}


def most_used(pack, shares, codec):
    """(layer, expert) of 03u4n's experts with a plane in `codec`, by coding router share, the most used first."""
    share = np.nanmean(shares["code"], axis=0)
    codes = layout(pack, {})
    held = np.argwhere((codes == CODECS.index(codec)).any(0))
    return sorted(map(tuple, held.tolist()), key=lambda at: -share[at])


def vq4_arms(pack, folder, shares, feedback=None):
    """Test arms: 03u4n with the IQ1_M planes that encode_vq4.py has encoded in VQ4B6: all of them, only those of
    gate and up, and only those of down. With the folder `feedback` also `vq4f`: all of them, and gate and up with
    error feedback where that folder has the expert."""
    share, arms = np.nanmean(shares["code"], axis=0), {"vq4": {}, "vq4-gate_up": {}, "vq4-down": {}}
    size = extents(CODECS)
    part, count, grown, better = 0.0, 0, dict.fromkeys(arms, 0), dict.fromkeys(arms, 0.0)
    for layer, expert in most_used(pack, shares, "iq1_m"):
        if not (folder / vq4.name(layer, expert)).exists():
            continue
        part, count = part + share[layer, expert], count + 1
        record, wanted = f"{layer}:{expert}", []
        for at, plane in enumerate(("gate_up", "down")):
            if pack.pairs[layer][at] == "iq1_m":
                wanted.append(plane)
                arms[f"vq4-{plane}"][record] = f"vq4b6:{plane}"
                more = size[at, CODECS.index("vq4b6")] - size[at, CODECS.index("iq1_m")]
                grown[f"vq4-{plane}"] += int(more)
                grown["vq4"] += int(more)
                gain = (
                    share[layer, expert]
                    * (plane_error("iq1_m")[at] - plane_error("vq4b6")[at])
                    * (2 - at)
                    / 3
                    / LAYERS
                )
                better[f"vq4-{plane}"] += gain
                better["vq4"] += gain
        arms["vq4"][record] = "vq4b6" if len(wanted) == 2 else f"vq4b6:{wanted[0]}"
    print(f"{count} experts with {part / LAYERS:.1%} of the coding router share;",
          ", ".join(f"{a}: {len(d)} experts, {grown[a] / 1e6:.0f} MB larger, weight error -{better[a]:.4f}"
                    for a, d in arms.items()))  # fmt: skip
    entry = {"vq4b6": {"dir": str(folder.resolve())}}
    if feedback:
        fed = {
            r: v.replace("vq4b6", "fed", 1)
            for r, v in arms["vq4"].items()
            if (feedback / vq4.name(*map(int, r.split(":")))).exists()
        }
        arms["vq4f"] = arms["vq4"] | fed
        entry["fed"] = {"dir": str(feedback.resolve())}
        used = sum(share[tuple(map(int, r.split(":")))] for r in fed) / LAYERS
        print(
            f"vq4f: {len(fed)} of them with error feedback, {used:.1%} of the coding router share"
        )
    return {"donors": entry, "null": False, "arms": {a: {"donor": d} for a, d in arms.items()}}


def changed_planes(pack, before, after):
    """Planes that `after` keeps and that `before` does not hold in the same codec, so that need encoding."""
    old, new = layout(pack, before), layout(pack, after)
    return int(((new >= 0) & (new != old)).sum()), int((new >= 0).sum())


def common_planes(pack, first, second):
    """The planes that two lists store in the same codec, {"LAYER:EXPERT": [gate and up, down]} with null for a
    plane that differs, so that they can be encoded before the choice between the lists."""
    one, two = layout(pack, first), layout(pack, second)
    same = (one == two) & (one >= 0) & (one != CODECS.index("mxfp4"))
    planes = {
        f"{x}:{e}": [CODECS[one[p, x, e]] if same[p, x, e] else None for p in (0, 1)]
        for x, e in np.argwhere(same.any(0)).tolist()
    }
    print(f"{int(same.sum())} planes are the same in both lists; the first needs",
          f"{int(((one >= 0) & ~same).sum())} others and the second {int(((two >= 0) & ~same).sum())},",
          "MXFP4 planes among them")  # fmt: skip
    return planes


def compare(shares, first, second):
    """What differs between two outputs of `final`, and what each costs every workload."""
    plans = [read_json(p) for p in (first, second)]
    codecs = [p["codecs"] | {r: ["mxfp4", "mxfp4"] for r in p["mxfp4"]} for p in plans]
    one, two = codecs
    print(f"A = {first}\nB = {second}")
    print(f"kept: A {len(one)}, B {len(two)}; only in A {len(one.keys() - two.keys())},",
          f"only in B {len(two.keys() - one.keys())}")  # fmt: skip
    changed = Counter(
        f"{'+'.join(one[r])} -> {'+'.join(two[r])}"
        for r in one.keys() & two.keys()
        if one[r] != two[r]
    )
    print(f"kept in both with another codec: {sum(changed.values())}", dict(changed.most_common()))
    for name in shares:
        share, cells = np.nanmean(shares[name], axis=0), []
        for table in codecs:
            kept, damage = np.zeros((LAYERS, N), bool), np.zeros((LAYERS, N))
            for record, (gate, down) in table.items():
                at = tuple(map(int, record.split(":")))
                kept[at] = True
                damage[at] = (2 * plane_error(gate)[0] + plane_error(down)[1]) / 3
            cells.append(
                (np.nanmean((share * ~kept).sum(1)) * 100, np.nanmean((share * damage).sum(1)))
            )
        print(f"  {name:7s}", "   ".join(f"{label}: missed {m:5.2f}%, weight error {e:.4f}"
                                         for label, (m, e) in zip("AB", cells, strict=True)))  # fmt: skip


def fallback(pack, shares, weights):
    """The first mixes again, but only experts that cal1 does not keep are removed."""
    arms = {}
    for count in MIX[:2]:
        raised, lowered, dropped = mix(pack, shares, weights, count, keep_core=True)
        arms[f"book-{count}-core"] = {
            "donor": dict.fromkeys(names(raised | lowered), "mxb3"),
            "drop": names(dropped),
        }
        kept = pack.kept & ~dropped
        for name in shares:
            share = np.nanmean(shares[name], axis=0)
            print(f"book-{count}-core: {int(kept.sum())} kept; {name} missed",
                  f"{np.nanmean((share * ~kept).sum(1)) * 100:.2f}%")  # fmt: skip
    return {"donors": {}, "null": False, "arms": arms}


def swaps(pack, shares, weights):
    lists = levers(pack, shares, weights)
    demoted = demotions(pack)
    arms = {}
    for name in ("swap-extras", "swap-any"):
        kept = lists[name]
        arms[name] = {"add": names(kept & ~pack.kept), "drop": names(pack.kept & ~kept)}
    arms["out-any"] = {"drop": arms["swap-any"]["drop"]}
    arms["fund-turn"] = demoted["arms"]["turn-xs"] | {"add": names(lists["fund-turn"] & ~pack.kept)}
    return {"donors": demoted["donors"], "weights": weights, "arms": arms}


def band_arms(pack, band, donors):
    inside = pack.kept & ~pack.native
    inside[[layer for layer in range(LAYERS) if layer not in band]] = False
    records = names(inside)
    out = {
        "donors": {},
        "arms": {
            "band-source": {"add": records},
            "band-gate_up": {"donor": dict.fromkeys(records, "source:gate_up")},
            "band-down": {"donor": dict.fromkeys(records, "source:down")},
        },
    }
    for name, entry in map(donor_entry, donors):
        have = {f"{a}:{b}" for a, row in enumerate(read_json(entry["ids"])) for b in row}
        if missing := set(records) - have:
            raise ValueError(f"{name} lacks {len(missing)} records of the band")
        out["donors"][name] = entry
        out["arms"][f"band-{name}"] = {"donor": dict.fromkeys(records, name)}
    return out


def layer_range(text):
    first, last = map(int, text.split("-"))
    if not 0 <= first <= last < LAYERS:
        raise argparse.ArgumentTypeError("expected FIRST-LAST within 0-39")
    return range(first, last + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "command",
        choices=(
            "report",
            "mix",
            "final",
            "ladder",
            "cover",
            "compare",
            "price",
            "plane-factor",
            "reencode",
            "listed",
            "raises",
            "downgrades",
            "vq4",
            "common",
            "fallback",
            "planes",
            "demote",
            "swap",
            "layers",
            "encode",
        ),
    )
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("other", type=Path, nargs="?")
    parser.add_argument("--routes", type=Path, nargs="+", default=[])
    parser.add_argument(
        "--also",
        type=Path,
        nargs="+",
        default=[],
        help="more files for cover, or the lists of raises",
    )
    parser.add_argument("--turn", type=float, default=0)
    parser.add_argument("--control", type=float, default=CONTROL_SHARE)
    parser.add_argument("--weights", type=json.loads, default=WEIGHTS)
    parser.add_argument("--core", choices=("free", "kept", "default", "frozen"), default="free")
    parser.add_argument("--mixes", action="store_true")
    parser.add_argument("--errors", type=json.loads, default={})
    parser.add_argument(
        "--codecs", nargs="+", choices=tuple(ERROR), default=USED, help="for final and ladder"
    )
    parser.add_argument("--results", type=Path, nargs="+", default=[])
    parser.add_argument("--drop-error", type=float)
    parser.add_argument("--speed-loss", type=float, help="at most this part of decode speed")
    parser.add_argument("--cost", type=read_json, default={}, help="a file that replaces COST")
    parser.add_argument("--gate-factor", type=float, default=1.0)
    parser.add_argument(
        "--without", nargs="+", default=[], help="weighted workloads known to lack routes"
    )
    parser.add_argument("--no-worse", type=layer_range, default=range(38, 40), help="layers, A-B")
    parser.add_argument("--worse-limit", type=float, help="at most this part of the coding share")
    parser.add_argument(
        "--total", type=int, help="bytes of all experts; default 03u4n's and its spare"
    )
    parser.add_argument(
        "--most-turn", type=float, help="raise --turn up to this while coding allows it"
    )
    parser.add_argument("--stay-near", type=Path, help="an earlier list, to change few codecs")
    parser.add_argument("--stay", type=float, default=0.1, help="how much better a change must be")
    parser.add_argument("--as", dest="as_list", type=Path, help="a list whose saved inputs to use")
    parser.add_argument("--band", type=layer_range)
    parser.add_argument("--donor", action="append", default=[])
    args = parser.parse_args()
    if (args.out is None) != (args.command == "report"):
        parser.error("every command except report writes one arms file")
    if (args.other is None) != (
        args.command not in ("compare", "listed", "downgrades", "vq4", "common")
    ):
        parser.error("only compare, listed and downgrades take two files")
    if args.as_list:
        saved = read_json(args.as_list)["inputs"]
        for name, value in saved.items():
            setattr(args, name, value)
        args.routes = [Path(x) for x in args.routes]
        args.stay_near = args.stay_near and Path(args.stay_near)
    if (args.band is None) != (args.command not in ("layers", "encode")):
        parser.error("--band belongs to layers and encode")
    if args.command == "layers":
        # c3fwd's own arms: the pack with every kept record of one layer at source precision.
        args.out.write_text(json.dumps({"arms": {}, "builtin": [f"iql{i}" for i in args.band]}))
        return
    if args.errors.keys() - ERROR.keys():
        parser.error(f"--errors knows only {list(ERROR)}")
    if any(isinstance(x, list) and (c == "mxb3" or len(x) != 2) for c, x in args.errors.items()):
        parser.error("--errors takes one number or [gate and up, down], and one number for mxb3")
    ERROR.update(args.errors)
    if args.cost.keys() - COST.keys():
        parser.error(f"--cost knows only {list(COST)}")
    set_cost(args.cost)
    if "mxb3" not in args.codecs:
        parser.error("the protected experts need mxb3")
    pack = Pack(
        args.codecs, args.total, read_json(args.stay_near) if args.stay_near else None, args.stay
    )
    if args.command == "listed":
        args.other.write_text(json.dumps(listed(pack, read_json(args.out), args.donor)))
        return
    if args.command == "raises":
        plans = {path.stem: read_json(path) for path in args.also}
        args.out.write_text(json.dumps(raises(pack, plans)))
        return
    if args.command == "encode":
        args.out.write_text(json.dumps(band_arms(pack, args.band, args.donor)))
        return
    if args.command == "demote":
        donor = donor_entry(args.donor[0]) if args.donor else None
        args.out.write_text(json.dumps(demotions(pack, donor)))
        return
    if args.command == "common":
        planes = common_planes(pack, read_json(args.out), read_json(args.also[0]))
        args.other.write_text(json.dumps(planes))
        return
    if args.command == "vq4":
        args.other.write_text(json.dumps(vq4_arms(pack, args.out, v4_shares(), *args.also)))
        return
    if args.command == "downgrades":
        spec = downgrades(pack, read_json(args.out), args.also[0], v4_shares())
        args.other.write_text(json.dumps(spec))
        return
    shares = all_shares(args.routes, args.control)
    absent = sorted(args.weights.keys() - shares.keys() - {"turn"})
    if args.command in ("final", "ladder") and absent != sorted(args.without):
        parser.error(f"without complete routes: {absent}; name exactly these with --without")
    if args.turn:
        if missing := {"off", "offdec"} - shares.keys():
            parser.error(f"turn control needs complete routes of {sorted(missing)}")
        shares["turn"] = turn_shares(args.routes)
        args.weights = args.weights | {"turn": args.turn}
    reads = traffic(args.weights, args.routes)
    if args.command == "cover":
        cover(pack, [args.out, *args.also], args.routes, v4_shares(), reads,
              args.gate_factor)  # fmt: skip
        return
    if args.command == "report":
        report(pack, shares, args.weights)
        return
    if args.command == "compare":
        compare(shares, args.out, args.other)
        return
    if args.command == "ladder":
        known = {k: v for k, v in args.weights.items() if k in shares}
        ladder(pack, shares, known, args.gate_factor, args.core, args.out,
               reads, args.speed_loss, args.no_worse)  # fmt: skip
        return
    if args.command == "final":
        if args.drop_error is None:
            parser.error("final needs --drop-error")
        known = {k: v for k, v in args.weights.items() if k in shares}

        def build(turn, weights=known):
            weights = weights | ({"turn": turn} if turn else {})
            return final(pack, shares, weights, args.drop_error, args.gate_factor, args.core,
                         traffic(args.weights | ({"turn": turn} if turn else {}), args.routes),
                         args.speed_loss, args.no_worse, args.worse_limit)  # fmt: skip

        if args.most_turn:
            args.turn = most_turn(
                pack, (shares["code"], v4_shares()["code"]), args.turn, args.most_turn, build
            )
            args.weights = args.weights | {"turn": args.turn}
        plan = build(args.turn)
        plan["inputs"] = {
            "drop_error": args.drop_error,
            "gate_factor": args.gate_factor,
            "core": args.core,
            "weights": {k: v for k, v in args.weights.items() if k != "turn"},
            "turn": args.turn,
            "control": args.control,
            "speed_loss": args.speed_loss,
            "no_worse": list(args.no_worse),
            "worse_limit": args.worse_limit,
            "without": args.without,
            "routes": [str(x.resolve()) for x in sweeps(args.routes)],
            "codecs": list(args.codecs),
            "total": args.total,
            "stay_near": str(args.stay_near.resolve()) if args.stay_near else None,
            "stay": args.stay,
            "errors": ERROR,
            "cost": COST,
        }
        args.out.write_text(list_text(plan))
        if pack.before:
            print(
                "  to encode anew: {} of {} planes".format(*changed_planes(pack, pack.before, plan))
            )
        return
    if args.command == "plane-factor":
        plane_factor(pack, shares, [read_json(x) for x in (args.out, *args.also)], args.results)
        return
    if args.command == "price":
        price(pack, shares, read_json(args.out), args.results)
        return
    if args.command == "reencode":
        known = {k: v for k, v in args.weights.items() if k in shares}
        args.out.write_text(json.dumps(reencode(pack, shares, known, args.donor[0], args.mixes)))
        return
    if args.command in ("mix", "planes", "fallback"):
        # A workload without routes has no say in the choice of experts, only in the verdict.
        known = {k: v for k, v in args.weights.items() if k in shares}
        build = {"mix": mixes, "planes": planes, "fallback": fallback}[args.command]
        args.out.write_text(json.dumps(build(pack, shares, known) | {"weights": args.weights}))
        return
    absent = sorted(set(args.weights) - set(shares))
    if absent:
        parser.error(f"no routes for {absent}; collect them or pass --weights without them")
    args.out.write_text(json.dumps(swaps(pack, shares, args.weights)))


if __name__ == "__main__":
    main()
