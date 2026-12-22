"""Missed router share and weight error of lists on sessions that no list was chosen on.

The collection's classes are TAG/context/GROUP and TAG/reply/GROUP. Each group of sessions is one unit of the 90% t
interval of the paired difference to 03u4n. A list is clearly worse if the whole interval of its missed share lies above
zero. KL uses the fit of the coding part of the dose test: 0.247 for each unit of weight error, 0.0025 for each
point missed.

Rows in stretches that the fitted text also has are in classes of their own, TAG/known-context/GROUP and
TAG/known-reply/GROUP. They count only with --all, which shows the share over every row that serving runs.

usage: unseen.py [--all] COLLECTION NAME=LIST...
"""

import sys
from pathlib import Path

import arms
import numpy as np

KL_ERROR, KL_POINT = 0.247, 0.0025
T95 = {4: 2.353, 5: 2.132, 6: 2.015, 7: 1.943, 8: 1.895}  # By number of groups.


def group_shares(collection, every=False):
    mass = {}
    for sweep in sorted(collection.glob("sweep-*")):
        for layer in range(arms.LAYERS):
            saved = np.load(sweep / f"layer-{layer:02d}.npz")
            for name, values in zip(saved["classes"].tolist(), saved["mass"], strict=True):
                tag, kind, group = name.split("/")
                if every:
                    kind = kind.removeprefix("known-")
                mass.setdefault((tag, group), {}).setdefault(kind, np.zeros((arms.LAYERS, arms.N)))[layer] += values  # fmt: skip
    return {key: arms.served(m["context"], m["reply"]) for key, m in sorted(mass.items())}


def read(pack, plan, shares):
    """[points missed, weight error] of a list in every group."""
    codecs, error = arms.layout(pack, plan), arms.plane_errors(arms.CODECS)
    kept = codecs[0] >= 0
    stored = np.where(kept, 2 * error[0][codecs[0]] + error[1][codecs[1]], 0) / 3
    return np.array([[100 * (s * ~kept).sum(1).mean(), (s * stored).sum(1).mean()] for s in shares])


def interval(values):
    half = T95[len(values)] * values.std(ddof=1) / len(values) ** 0.5
    return f"{values.mean():+.3f} [{values.mean() - half:+.3f}, {values.mean() + half:+.3f}]"


def main():
    every = sys.argv[1] == "--all"
    first, *lists = sys.argv[1 + every :]
    collection, named = Path(first), dict(a.split("=", 1) for a in lists)
    arms.ERROR["vq4b6"] = [0.086, 0.115]
    pack, shares = arms.Pack(), list(group_shares(collection, every).values())
    if not all(np.isfinite(s).all() for s in shares):
        raise ValueError("a group has no rows in a layer")
    today = read(pack, {}, shares)
    print(f"{len(shares)} groups; 03u4n: missed {today[:, 0].mean():.2f}%, weight error {today[:, 1].mean():.4f}")  # fmt: skip
    for name, path in named.items():
        found = read(pack, arms.read_json(path), shares)
        points, error = (found - today).T
        worse = points.mean() > T95[len(points)] * points.std(ddof=1) / len(points) ** 0.5
        print(f"{name}: missed {found[:, 0].mean():.2f}%, difference {interval(points)} points,",
              f"worse in {int((points > 0).sum())} of {len(points)} groups{', CLEARLY WORSE' if worse else ''};",
              f"weight error {found[:, 1].mean():.4f}; KL from missing {KL_POINT * points.mean():+.4f},",
              f"from weight error {KL_ERROR * error.mean():+.4f}")  # fmt: skip


if __name__ == "__main__":
    main()
