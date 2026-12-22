"""Weigh the keep list by workload and write the test arms for forward.py (CPU only).

A workload's share of a layer is the router weight that the full model gives each of the 384 experts
on the rows that serving runs there. Layers 0-19 see prompt and reply rows (reply rows count four
times, as in the v4 selection); layers 20-39 see reply rows only, because replay prefill skips them
for all but the last 128 prompt rows. "Missed" is the share that falls on removed experts.

`--turn W` adds the turn control of thinking-off conversations as a workload of its own with weight W, beside
the others. It is for lists that must protect turn starts; its rows come from collect.py.

Every share is measured on two halves with no common task. An expert enters on the smaller of its two
half values and leaves on the larger one, so a swap must hold in both halves.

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
       arms.py reencode OUT.json --donor NAME=DIR [--mixes]
                                                   03u4n with the same experts and codecs, encoded anew;
                                                   with --mixes also under two of the mixes
       arms.py listed  FINAL.json OUT.json --donor CODEC=DIR...
                                                   the output of `final` as one test arm, from one
                                                   directory of encoded experts for each 1-2-bit codec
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

--errors '{"iq1_m": 0.11, ...}' replaces the codec errors in every command, for a better encoder.
"""

import argparse
import contextlib
import csv
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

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
ERROR = {"iq1_m": 0.182, "iq2_xxs": 0.110, "iq2_xs": 0.082, "mxb3": 0.0124}
SEGMENT = {"iq1_m": 56, "iq2_xxs": 66, "iq2_xs": 74, "mxb3": 105}  # Bytes per 256 weights.
PLANE_SEGMENTS = 2304 * 5120 // 256
PRICES = (0.45, 0.6, 0.8, 1.0, 1.15, 1.25, 1.6, 2.0, 3.0)
MIX = (1000, 2000, 3000, 4000)
MEASURED = {(38, 215), (37, 16), (38, 319), (19, 130)}  # Gains measured on held-out decisions.
CLIPPED = {(8, 237), (10, 102), (10, 278), (39, 182)}  # Peak weights that IQ2 clips.
LOOP_PROTECTED = {(15, 77), (14, 98), (12, 132)}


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


class Pack:
    def __init__(self):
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
                    self.error[layer] = 2 * ERROR[first] + ERROR[down]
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
    for sweep in (s for d in directories for s in sorted(d.glob("sweep-*"))):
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
            total = {k: mass.get(f"{workload}/{k}/{half}", 0) for k in KINDS}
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


def final(pack, shares, weights, drop_error, gate_factor, core="free"):
    """Choose removal or a codec per plane for all 384 experts at the pack's byte total.

    Damage is an expert's share times its weight error, twice for gate and up; a removed expert
    counts as `drop_error` on all three planes. Both that and `gate_factor`, the extra harm of an
    error in gate and up, come from the mix and plane tests. For a price per byte every expert takes
    its cheapest option, and the price is the one that fills the pack.
    """
    share = combine(shares, weights, lambda a, b: (a + b) / 2)
    kinds = pack.classes()
    fixed = np.zeros_like(pack.kept)
    for record in kinds["super"] + kinds["measured"]:
        fixed[record] = True
    budget = float((pack.bytes[:, None] * (pack.kept & ~pack.native)).sum())
    budget += float(NATIVE_BYTES) * int((pack.native & ~fixed).sum()) + SPARE_BYTES
    codecs = list(ERROR)
    error = np.array([ERROR[c] for c in codecs])
    size = np.array([SEGMENT[c] for c in codecs]) * PLANE_SEGMENTS
    # Codecs that the rule for cal1's experts forbids, by plane pair.
    barred = np.zeros((2, LAYERS, N, len(codecs)), bool)
    if core in ("default", "frozen"):
        for layer, pair in pack.pairs.items():
            for plane, codec in enumerate(pair):
                allowed = {codec, "mxb3"} if core == "default" else {codec}
                barred[plane, layer, pack.core[layer]] = [c not in allowed for c in codecs]

    # The other records that 03u4n keeps at source precision protect turn control and rare extremes.
    # Router share understates them, so they stay, at 3 bits and no lower.
    protected = pack.native & ~fixed
    barred[:, protected] = [c != "mxb3" for c in codecs]

    def choose(price):
        cost, spent, picks = 0, 0, []
        for plane, (factor, planes) in enumerate(((2 * gate_factor, 2), (1, 1))):
            options = share[..., None] * factor * error + price * planes * size
            options = np.where(barred[plane], np.inf, options)
            pick = options.argmin(-1)
            picks.append(pick)
            cost = cost + options.min(-1)
            spent = spent + planes * size[pick]
        keep = (cost < share * drop_error * (2 * gate_factor + 1)) & ~fixed
        for record in LOOP_PROTECTED:
            keep[record] = True
        if core != "free":
            keep |= pack.core & ~fixed
        keep |= protected
        return keep, picks, float((spent * keep).sum())

    low, high = 0.0, 1.0
    for _ in range(100):
        middle = (low + high) / 2
        low, high = (middle, high) if choose(middle)[2] > budget else (low, middle)
    keep, picks, spent = choose(high)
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
    damage = (2 * error[picks[0]] + error[picks[1]]) * keep / 3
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
    }


def turn_mass(directories):
    """Router weight of thinking-off turn control by workload, kind and half; `turn start` rows are a
    kind of their own only where they were collected apart."""
    mass = defaultdict(lambda: np.zeros((LAYERS, N)))
    for sweep in (s for d in directories for s in sorted(d.glob("sweep-*"))):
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


def cover(pack, files, directories, shares):
    whole = v4_shares() | new_shares(directories, 0)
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
    print(f"{'':20s}", "  ".join(f"{g:>18s}" for g in groups), "  coding missed")
    code = np.nanmean(shares["code"], axis=0)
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
            tail = "" if part else f"  {(code * (level == 0)).sum(1).mean():.2%}"
            print(f"{(part or name):20s}", "  ".join(f"{c:>18s}" for c in cells), tail)
    print("\nmissed share of all served rows, layers 0-19 / 20-39 / all, in %")
    print(f"{'':20s}", "  ".join(f"{g:>18s}" for g in whole))
    for name, changes in lists.items():
        gone = precision(pack, changes) == 0
        cells = [" / ".join("   -" if x is None else f"{x:4.1f}" for x in missed(~gone, np.nanmean(v, axis=0)))
                 for v in whole.values()]  # fmt: skip
        print(f"{name:20s}", "  ".join(f"{c:>18s}" for c in cells))


def ladder(pack, shares, weights, gate_factor, core, out):
    """Lists for PRICES, and for each the coding damage and the price at which it equals 03u4n's.

    Damage is weight error + price * missed share. A list is better than 03u4n on coding, by this model,
    as long as the measured price stays below its break-even price.
    """
    out.mkdir(exist_ok=True)
    today = {
        name: arm_costs(pack, halves, {"arms": {}})["packed"] for name, halves in shares.items()
    }

    def show(label, kept, raised, costs, even):
        cells = (f"{costs[n][1]:7.2%} {costs[n][0]:.4f}" for n in shares)
        print(f"{label:7s} {kept:5d} {raised:5d}  ", "   ".join(cells), f"  {even}")

    print("price    kept  mxb3  ", "   ".join(f"{n + ' missed, error':>14s}" for n in shares),
          "  coding breaks even at")  # fmt: skip
    show("03u4n", int(pack.kept.sum()), 0, today, "")
    for price in PRICES:
        with contextlib.redirect_stdout(io.StringIO()):
            plan = final(pack, shares, weights, price, gate_factor, core)
        (out / f"price-{price:.2f}.json").write_text(list_text(plan))
        kept, damage = np.zeros_like(pack.kept), np.zeros((LAYERS, N))
        for record in plan["mxfp4"]:
            kept[tuple(map(int, record.split(":")))] = True
        for record, (gate, down) in plan["codecs"].items():
            at = tuple(map(int, record.split(":")))
            kept[at], damage[at] = True, (2 * ERROR[gate] + ERROR[down]) / 3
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
        if gate != down:
            raise ValueError(f"{record}: a test arm takes one codec for a whole expert")
        if gate != "mxb3" and not (gate in have and have[gate][at]):
            raise ValueError(f"{record}: no {gate} encoding")
        kept[at], donor[record] = True, gate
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
                damage[at] = (2 * ERROR.get(gate, 0) + ERROR.get(down, 0)) / 3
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
            "reencode",
            "listed",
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
    parser.add_argument("--also", type=Path, nargs="+", default=[], help="more files for cover")
    parser.add_argument("--turn", type=float, default=0)
    parser.add_argument("--control", type=float, default=CONTROL_SHARE)
    parser.add_argument("--weights", type=json.loads, default=WEIGHTS)
    parser.add_argument("--core", choices=("free", "kept", "default", "frozen"), default="free")
    parser.add_argument("--mixes", action="store_true")
    parser.add_argument("--errors", type=json.loads, default={})
    parser.add_argument("--results", type=Path, nargs="+", default=[])
    parser.add_argument("--drop-error", type=float)
    parser.add_argument("--gate-factor", type=float, default=1.0)
    parser.add_argument("--band", type=layer_range)
    parser.add_argument("--donor", action="append", default=[])
    args = parser.parse_args()
    if (args.out is None) != (args.command == "report"):
        parser.error("every command except report writes one arms file")
    if (args.other is None) != (args.command not in ("compare", "listed")):
        parser.error("only compare and listed take two files")
    if (args.band is None) != (args.command not in ("layers", "encode")):
        parser.error("--band belongs to layers and encode")
    if args.command == "layers":
        # c3fwd's own arms: the pack with every kept record of one layer at source precision.
        args.out.write_text(json.dumps({"arms": {}, "builtin": [f"iql{i}" for i in args.band]}))
        return
    if args.errors.keys() - ERROR.keys():
        parser.error(f"--errors knows only {list(ERROR)}")
    ERROR.update(args.errors)
    pack = Pack()
    if args.command == "listed":
        args.other.write_text(json.dumps(listed(pack, read_json(args.out), args.donor)))
        return
    if args.command == "encode":
        args.out.write_text(json.dumps(band_arms(pack, args.band, args.donor)))
        return
    if args.command == "demote":
        donor = donor_entry(args.donor[0]) if args.donor else None
        args.out.write_text(json.dumps(demotions(pack, donor)))
        return
    shares = v4_shares() | new_shares(args.routes, args.control)
    if args.turn:
        shares["turn"] = turn_shares(args.routes)
        args.weights = args.weights | {"turn": args.turn}
    if args.command == "cover":
        cover(pack, [args.out, *args.also], args.routes, v4_shares())
        return
    if args.command == "report":
        report(pack, shares, args.weights)
        return
    if args.command == "compare":
        compare(shares, args.out, args.other)
        return
    if args.command == "ladder":
        known = {k: v for k, v in args.weights.items() if k in shares}
        if absent := sorted(args.weights.keys() - shares.keys()):
            print("no routes yet, so without a say in these lists:", " ".join(absent))
        ladder(pack, shares, known, args.gate_factor, args.core, args.out)
        return
    if args.command == "final":
        if args.drop_error is None:
            parser.error("final needs --drop-error")
        known = {k: v for k, v in args.weights.items() if k in shares}
        plan = final(pack, shares, known, args.drop_error, args.gate_factor, args.core)
        args.out.write_text(list_text(plan))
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
