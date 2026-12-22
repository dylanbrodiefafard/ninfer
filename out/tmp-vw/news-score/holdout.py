"""Refuse panels that contain a session of the locked v4 holdout.

usage: holdout.py --manifest MANIFEST [--groups PREFIXES] [any other arguments of a scoring run]

A sequence is refused if its file equals a holdout session, or if it starts like one for longer than

- any v4 calibration session does (plus MARGIN tokens), which leaves the shared system prompts free; or
- up to the first scored row, so no scored row can lie in a holdout session's start.

It exits with status 1 and names the sequences. A missing holdout folder is an error, not a pass. It
does not find holdout text in the middle of a sequence.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from c3panel import read_groups, stream_specs

V4 = Path("/home/battlefront/ai/deepseek-1214-calib/private/corrected-calib-1214-v4")
MARGIN = 32


def common_start(a, b):
    size = min(len(a), len(b))
    different = np.flatnonzero(a[:size] != b[:size])
    return int(different[0]) if len(different) else size


def sessions(folder):
    rows = json.loads((folder / "manifest.json").read_text())["sessions"]
    if not rows:
        raise ValueError(f"no sessions in {folder}")
    return [np.fromfile(folder / row["tokens"], "<u4") for row in rows]


class Holdout:
    def __init__(self, root=V4):
        self.sessions = sessions(root / "evaluation")
        fitted = sessions(root / "calibration")
        self.shared = [max(common_start(s, f) for f in fitted) for s in self.sessions]
        self.hashes = {hashlib.sha256(s.tobytes()).digest() for s in self.sessions}

    def contains(self, ids, first_scored=None):
        if hashlib.sha256(ids.tobytes()).digest() in self.hashes:
            return True
        for session, shared in zip(self.sessions, self.shared, strict=True):
            start = common_start(ids, session)
            if start > shared + MARGIN or (first_scored is not None and start > first_scored):
                return True
        return False


def refused(manifest, prefixes, holdout):
    """Names of the selected sequences that contain a holdout session."""
    names = []
    for _, group in read_groups(manifest, prefixes):
        for name, path, _, _, probes, _ in stream_specs(group):
            first = min((p["pos"] for p in probes), default=None)
            if holdout.contains(np.fromfile(path, "<u4"), first):
                names.append(name)
    return names


def check(manifest, prefixes, root=V4):
    if names := refused(manifest, prefixes, Holdout(root)):
        sys.exit(f"locked v4 holdout sessions in {manifest}: {', '.join(names)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--groups", default="")
    args, _ = parser.parse_known_args()
    check(args.manifest, args.groups)


if __name__ == "__main__":
    main()
