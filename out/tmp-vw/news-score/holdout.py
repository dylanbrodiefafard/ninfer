"""Refuse panels and corpora that contain a session of a locked test set.

usage: holdout.py --manifest MANIFEST [--groups PREFIXES] [any other arguments of a scoring run]
       holdout.py lock NAME --sessions MANIFEST --known MANIFEST...
       holdout.py list
       holdout.py scan DIR...   every refusal in the panels and corpora below the folders

LOCKS/sets.json lists the locked sets with the SHA-256 of their files. A set's file holds hashes, not
tokens. They hide the text only from someone who does not already know most of it, so they stay
private. A session that could be recognised neither by its start nor by its text cannot be locked.
`--known` names corpora whose text may be used, such as calibration sessions: what a locked
session shares with them, for example a system prompt, does not count.

A sequence is refused if

- its tokens equal a locked session;
- it starts like one for more than MARGIN tokens beyond what any known session shares with it; or
- RUN tokens in a row, anywhere in it, are locked text of which no WINDOW tokens occur in the known
  sessions. This finds a session that was cut, or rendered with a different start.

The check exits with status 1 and names the sequences. A missing, empty or changed list or set is an
error, not a pass. It does not find shorter pieces away from a start, text that is also in the known
sessions, or text that was rewritten or tokenized differently.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from c3panel import read_groups, stream_specs

LOCKS = Path("/home/battlefront/ai/deepseek-1214-calib/private/locked-sets")
MARGIN = 32
WINDOW = 32
RUN = 256  # The longest harmless shared piece in the panels of 2026-12-22 has 164 tokens.


def digest(ids):
    return hashlib.sha256(np.asarray(ids, "<u4").tobytes()).hexdigest()


def common_start(a, b):
    size = min(len(a), len(b))
    different = np.flatnonzero(a[:size] != b[:size])
    return int(different[0]) if len(different) else size


def windows(ids):
    """A 64-bit hash of every WINDOW consecutive tokens."""
    count = max(len(ids) - WINDOW + 1, 0)
    out = np.zeros(count, np.uint64)
    ids = ids.astype(np.uint64)
    for i in range(WINDOW):
        out = out * np.uint64(1099511628211) + ids[i : i + count] + np.uint64(1)
    return out


def longest_run(marks):
    edges = np.flatnonzero(np.diff(np.concatenate([[0], marks.astype(np.int8), [0]])))
    return int((edges[1::2] - edges[::2]).max(initial=0))


def sessions(manifest):
    rows = json.loads(manifest.read_text())["sessions"]
    if not rows:
        raise ValueError(f"no sessions in {manifest}")
    return [np.fromfile(manifest.parent / row["tokens"], "<u4") for row in rows]


def read_list(locks):
    entries = json.loads((locks / "sets.json").read_text())
    if not entries:
        raise ValueError(f"no locked sets in {locks}")
    if stray := {path.stem for path in locks.glob("*.npz")} - set(entries):
        raise ValueError(f"locked sets missing from {locks / 'sets.json'}: {sorted(stray)}")
    return entries


def lock(name, manifest, known, locks=LOCKS):
    """Add the sessions of a manifest to the list. A locked set is never replaced.

    Returns the entry and, for each session, its length, the start that identifies it, its share of
    windows that no known session has, and its longest run of such text. Low values can mean that
    `known` holds an earlier part of the same session, so read them before relying on the set.
    """
    locks.mkdir(mode=0o700, parents=True, exist_ok=True)
    listing = locks / "sets.json"
    entries = read_list(locks) if listing.exists() or any(locks.glob("*.npz")) else {}
    path = locks / f"{name}.npz"
    if name in entries or path.exists():
        raise ValueError(f"{name} is already locked")
    locked, free = sessions(manifest), [s for m in known for s in sessions(m)]
    common = np.unique(np.concatenate([windows(s) for s in free]))
    found = np.unique(np.concatenate([windows(s) for s in locked]))
    starts = [max(common_start(s, f) for f in free) + MARGIN + 1 for s in locked]
    report = []
    for i, (s, n) in enumerate(zip(locked, starts, strict=True)):
        own = ~np.isin(windows(s), common)
        run = longest_run(own) + WINDOW - 1 if own.any() else 0
        if n > len(s) and run < RUN:
            raise ValueError(f"session {i} has no text of its own: is it in a known corpus?")
        share = round(float(own.mean()), 3) if len(own) else 0.0
        report.append({"tokens": len(s), "start": n, "own_share": share, "own_run": run})
    starts = [(n, digest(s[:n])) for s, n in zip(locked, starts, strict=True) if n <= len(s)]
    np.savez(
        path,
        files=np.array([digest(s) for s in locked]),
        lengths=np.array([n for n, _ in starts], np.int64),
        starts=np.array([h for _, h in starts], "U64"),
        windows=np.setdiff1d(found, common, assume_unique=True),
    )
    path.chmod(0o600)
    entries[name] = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "sessions": len(locked),
        "recognised_by_text": sum(row["own_run"] >= RUN for row in report),
    }
    staged = locks / "sets.json.new"
    staged.write_text(json.dumps(entries, indent=1) + "\n")
    staged.chmod(0o600)
    staged.replace(listing)
    return entries[name], report


class Locked:
    def __init__(self, locks=LOCKS):
        self.files, self.starts, found = set(), {}, []
        for name, entry in read_list(locks).items():
            path = locks / f"{name}.npz"
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError(f"{path} is not the set that was locked")
            with np.load(path) as arrays:
                self.files.update(arrays["files"].tolist())
                for n, h in zip(arrays["lengths"].tolist(), arrays["starts"].tolist(), strict=True):
                    self.starts.setdefault(n, set()).add(h)
                found.append(arrays["windows"])
        self.windows = np.unique(np.concatenate(found))

    def contains(self, ids):
        return (
            digest(ids) in self.files
            or any(n <= len(ids) and digest(ids[:n]) in h for n, h in self.starts.items())
            or longest_run(np.isin(windows(ids), self.windows)) > RUN - WINDOW
        )


def refused(manifest, prefixes, locked):
    """Names of the selected sequences of a panel that contain a locked session."""
    return [
        name
        for _, group in read_groups(manifest, prefixes)
        for name, path, *_ in stream_specs(group)
        if locked.contains(np.fromfile(path, "<u4"))
    ]


def stop(source, names):
    if names:
        sys.exit(f"locked test sessions in {source}: {', '.join(names)}")


def check(manifest, prefixes, locks=LOCKS):
    stop(manifest, refused(manifest, prefixes, Locked(locks)))


def refused_sessions(manifest, locked):
    names = [row["tokens"] for row in json.loads(manifest.read_text())["sessions"]]
    return [n for n in names if locked.contains(np.fromfile(manifest.parent / n, "<u4"))]


def check_corpus(manifest, locks=LOCKS):
    """The same check for the sessions of a corpus that is collected or fitted."""
    stop(manifest, refused_sessions(manifest, Locked(locks)))


def scan(folders, locks=LOCKS):
    """Yield every panel or corpus manifest below the folders with its refused sequences."""
    locked = Locked(locks)
    for manifest in sorted(m for f in folders for m in f.rglob("manifest.json")):
        content = json.loads(manifest.read_text())
        if not isinstance(content, dict):
            continue
        try:
            if "groups" in content:
                yield manifest, refused(manifest, "", locked)
            elif any("tokens" in row for row in content.get("sessions", [])):
                yield manifest, refused_sessions(manifest, locked)
        except FileNotFoundError as error:
            yield manifest, [f"not checked, missing {error.filename}"]


def main():
    os.umask(0o077)
    if sys.argv[1:2] == ["list"]:
        Locked()  # Checks every file against the list.
        print(json.dumps(read_list(LOCKS), indent=1))
    elif sys.argv[1:2] == ["scan"]:
        checked = 0
        for manifest, names in scan([Path(f) for f in sys.argv[2:]]):
            checked += 1
            if names:
                print(manifest, " ".join(names))
        if not checked:
            sys.exit("no panel or corpus found")
        print(f"{checked} panels and corpora checked")
    elif sys.argv[1:2] == ["lock"]:
        parser = argparse.ArgumentParser(prog="holdout.py lock")
        parser.add_argument("name")
        parser.add_argument("--sessions", type=Path, required=True)
        parser.add_argument("--known", type=Path, nargs="+", required=True)
        args = parser.parse_args(sys.argv[2:])
        entry, report = lock(args.name, args.sessions, args.known)
        for i, row in enumerate(report):
            print(i, json.dumps(row))
        print(json.dumps(entry))
    else:
        parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
        parser.add_argument("--manifest", type=Path, required=True)
        parser.add_argument("--groups", default="")
        args, _ = parser.parse_known_args()
        check(args.manifest, args.groups)


if __name__ == "__main__":
    main()
