"""Does text that 03u4n wrote favour the experts that 03u4n keeps? (CPU only)

`build` makes a comparison corpus for collect.py from sessions of the main corpus: work replies written by the
full model (`cmp_full`) and by 03u4n (`cmp_pack`). A class is WORKLOAD/{reply,context}/UNIT. Units are single
sessions, or groups of sessions with few replies. No unit is called A or B, so arms.py and merge.py cannot
use these classes for a list or for importance.

`read` compares the units in layers 20-39, where only replies run in serving. The collection of extra_review adds
its halves of `reply_pack` as two more units of 03u4n's text.

  distance  the squared difference of two units' router shares, mean over layers. The shift between the groups is
            the mean distance across them minus half the sum of the mean distances inside each. Sampling noise
            cancels in it. It is given in units of the mean distance inside `cmp_full`.
  favour    (kept share on replies - on context) of 03u4n's writing, minus the same for the full model's, in points.
            90% Welch t interval over units. A positive value means that 03u4n's text favours its own experts.

usage: reply_source.py build OUT_ROOT
       reply_source.py read COLLECTION [REVIEW_COLLECTION]
"""

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import arms
import numpy as np

MAIN = arms.PRIVATE / "c4x-20261221/panel/corpus"
SKIP = ("0083.u32",)  # Shares text with a locked test session.
OWN_UNIT = {"chat_regenerated": 1400, "work": 600}  # Reply rows of a session that is a unit alone.
LEAST = {"chat_regenerated": 200, "work": 0}
GROUPS = {"chat_regenerated": 4, "work": 1}
NAMES = {"chat_regenerated": "cmp_full", "work": "cmp_pack"}
IGNORED = 255
MOST_SHIFT, MOST_FAVOUR = 0.5, 0.7  # The limits of plan section 4m, fixed before any count.
REVIEW, WORK = "extra_review", "cmp_pack"
# By degrees of freedom, from 1 to 12; more count as 12.
T95 = (6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812, 1.796, 1.782)


def build(root):
    manifest = json.loads((MAIN / "manifest.json").read_text())
    kinds = np.array([c.split("/")[1] for c in manifest["classes"]] + [""] * 256, dtype=object)
    picked, small = [], defaultdict(list)
    for row in manifest["sessions"]:
        cohort = row["workload"]
        if cohort not in NAMES or row["tokens"] in SKIP:
            continue
        kind = kinds[np.fromfile(MAIN / row["labels"], np.uint8)]
        reply, context = np.isin(kind, arms.REPLY_KINDS), np.isin(kind, ("context", "tail"))
        entry = [row, reply, context, None]
        if reply.sum() >= OWN_UNIT[cohort]:
            entry[3] = f"{NAMES[cohort]}:{row['tokens'][:4]}"
        elif reply.sum() >= LEAST[cohort]:
            small[cohort].append(entry)
        else:
            continue
        picked.append(entry)
    for cohort, entries in small.items():
        entries.sort(key=lambda e: -e[1].sum())
        for i, entry in enumerate(entries):
            entry[3] = f"{NAMES[cohort]}:group{i % GROUPS[cohort]}"
    corpus = root / "panel/corpus"
    corpus.mkdir(parents=True)
    classes, sessions, rows = [], [], defaultdict(lambda: [0, 0])
    for row, reply, context, place in picked:
        name, unit = place.split(":")
        labels = np.full(row["length"], IGNORED, np.uint8)
        for i, (kind, mask) in enumerate((("reply", reply), ("context", context))):
            if not mask.any():
                continue
            label = f"{name}/{kind}/{unit}"
            if label not in classes:
                classes.append(label)
            labels[mask] = classes.index(label)
            rows[f"{name}/{unit}"][i] += int(mask.sum())
        labels.tofile(corpus / row["labels"])
        (corpus / row["tokens"]).write_bytes((MAIN / row["tokens"]).read_bytes())
        sessions.append({k: row[k] for k in ("tokens", "labels", "length")} | {"workload": name})
    (corpus / "manifest.json").write_text(json.dumps({"classes": classes, "sessions": sessions}))
    print(json.dumps({"sessions": len(sessions), "tokens": sum(s["length"] for s in sessions)}))
    for unit, (reply, context) in sorted(rows.items()):
        print(f"{unit}: {reply} reply rows, {context} context rows")


def shares(directories):
    """(workload, kind, unit) -> router share [layer, expert] of layers 20-39."""
    for d in directories:
        manifest = json.loads((d.parent / "panel/corpus/manifest.json").read_text())
        planned = {name.split("/")[0] for name in manifest["classes"]}
        if missing := planned - arms.complete([d]):
            raise SystemExit(f"{d}: incomplete, missing rows of {sorted(missing)}")
    mass = defaultdict(lambda: np.zeros((arms.LAYERS - arms.DECODER, arms.N)))
    for sweep in arms.sweeps(directories):
        for layer in range(arms.DECODER, arms.LAYERS):
            with np.load(sweep / f"layer-{layer:02d}.npz") as saved:
                for name, values in zip(saved["classes"].tolist(), saved["mass"], strict=True):
                    workload, kind, unit = name.split("/")
                    kind = {"tail": "context", "reply_pack": "reply"}.get(kind, kind)
                    mass[workload, kind, unit][layer - arms.DECODER] += values
    return {key: m / m.sum(1, keepdims=True) for key, m in mass.items()}


def shift(full, pack):
    """The shift between two groups and the mean distance inside the first, over pairs of units."""

    def mean(a, b, same):
        pairs = [(x, y) for i, x in enumerate(a) for j, y in enumerate(b) if not same or i < j]
        return np.mean([((x - y) ** 2).sum(1).mean() for x, y in pairs])

    inside = mean(full, full, True)
    return mean(full, pack, False) - (inside + mean(pack, pack, True)) / 2, inside


def welch(a, b):
    """Mean of `b` minus mean of `a` with a 90% interval."""
    va, vb = np.var(a, ddof=1) / len(a), np.var(b, ddof=1) / len(b)
    freedom = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    middle, half = np.mean(b) - np.mean(a), T95[min(int(freedom), 12) - 1] * np.sqrt(va + vb)
    return middle, middle - half, middle + half


def work_outcome(favour, low, _high):
    """These replies count already, so noise alone must not remove them."""
    if favour <= MOST_FAVOUR:
        return "keep counting"
    return "context only" if low > 0 else "open: keep counting until a cleaner test"


def read(directories):
    found, kept = shares(directories), arms.Pack().kept[arms.DECODER :]
    units, gain = defaultdict(list), {}
    for workload, kind, unit in sorted(found):
        if kind == "reply":
            units[workload].append((found[workload, kind, unit], found[workload, "context", unit]))
            on = [100 * float((x * kept).sum(1).mean()) for x in units[workload][-1]]
            gain.setdefault(workload, []).append(on[0] - on[1])
            print(f"{workload}/{unit}: kept {on[0]:.2f}% on replies, {on[1]:.2f}% on context")
    full, own, results = units.pop("cmp_full"), sorted(units), {}
    for title, names in [("all text of 03u4n", own), *((w, [w]) for w in own)]:
        pack = [u for w in names for u in units[w]]
        results[title] = []
        for part, text in enumerate(("replies", "context")):
            moved, inside = shift([u[part] for u in full], [u[part] for u in pack])
            results[title].append(moved / inside)
            print(f"{title}: shift on {text} {moved / inside:.2f} of the distance inside cmp_full")
        favour = welch(gain["cmp_full"], [g for w in names for g in gain[w]])
        results[title] += favour
        print("{}: favour {:+.2f} points ({:+.2f} to {:+.2f})".format(title, *favour))

    def verdict(what, *points):
        for text, value, limit in points:
            print(f"{'pass' if value <= limit else 'FAIL'}: {text} {value:+.2f}, limit {limit}")
        print(f"{what}: {'passed' if all(v <= limit for _, v, limit in points) else 'NOT passed'}")

    if REVIEW in results:
        verdict(
            "replies of the review may count",
            ("shift of the review's replies", results[REVIEW][0], MOST_SHIFT),
            (
                "favour of all text of 03u4n, upper end",
                results["all text of 03u4n"][4],
                MOST_FAVOUR,
            ),
            ("favour of the review, mean", results[REVIEW][2], MOST_FAVOUR),
        )
    else:
        print("no verdict on the review: its collection was not given")
    print(f"replies of the private coding chats: {work_outcome(*results[WORK][2:])}")


def main():
    os.umask(0o077)
    if len(sys.argv) == 3 and sys.argv[1] == "build":
        root = Path(sys.argv[2]).resolve()
        if not root.is_relative_to(arms.PRIVATE.resolve()):
            raise SystemExit(f"the corpus must stay under {arms.PRIVATE}")
        build(root)
    elif len(sys.argv) in (3, 4) and sys.argv[1] == "read":
        read([Path(p) for p in sys.argv[2:]])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
