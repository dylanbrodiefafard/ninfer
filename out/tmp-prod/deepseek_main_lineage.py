#!/usr/bin/env python3
"""Enforce the production DeepSeek commit lineage before cutover."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

LEGACY_REVISION = "5bda55aba93f0ae1134a6a2dfb6a8e5cb7c51301"
LEGACY_SHA = "50f515b7624b66af6febc906827fb9f0c7bc7e9801ccd29096261ad7469df097"
FIRST_RELEASE = (LEGACY_REVISION, "839e7ab0fe68cc067ed3d8bfe969026759245396")


def git(checkout, *args):
    return subprocess.check_output(["git", "-C", checkout, *args], text=True).strip()


def last_revision(incidents):
    manifests = []
    for pack in incidents.iterdir():
        if not pack.is_dir():
            continue
        for start in pack.iterdir():
            if not start.is_dir():
                continue
            try:
                manifests.append(json.loads((start / "manifest.json").read_text()))
            except FileNotFoundError:
                continue
    if not manifests:
        return None
    last = max(manifests, key=lambda item: item["start_time_utc"])
    if "source_revision" in last:
        return last["source_revision"]
    if last["server_sha256"] == LEGACY_SHA:
        return None  # The legacy manifest predates revision recording.
    raise ValueError("last production manifest has no known source revision")


def verify(checkout, incidents, revision, allow_rollback):
    def commit(value):
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{9,40}", value):
            raise ValueError(f"invalid source revision: {value!r}")
        return git(checkout, "rev-parse", "--verify", f"{value}^{{commit}}")

    candidate = commit(revision)
    main = git(checkout, "rev-parse", "--verify", "refs/heads/deepseek-main^{commit}")
    previous = last_revision(incidents)
    required = tuple(map(commit, FIRST_RELEASE if previous is None else (previous,)))
    status = subprocess.run(
        ["git", "-C", checkout, "merge-base", "--is-ancestor", candidate, main], check=False
    ).returncode
    if status not in (0, 1):
        raise ValueError("cannot inspect deepseek-main ancestry")
    off_main = status == 1
    lost = git(checkout, "log", "--oneline", *required, "--not", candidate)
    if off_main:
        print(f"Source {candidate} is not on deepseek-main ({main})", file=sys.stderr)
    if lost:
        print(f"Production commits missing from {candidate}:\n{lost}", file=sys.stderr)
    if off_main or lost:
        if not allow_rollback:
            raise ValueError(
                "production lineage check failed; --allow-rollback requires explicit approval"
            )
        print("Production lineage override requested.", file=sys.stderr)
    return candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout")
    parser.add_argument("incidents", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--allow-rollback", action="store_true")
    args = parser.parse_args()
    try:
        print(verify(args.checkout, args.incidents, args.revision, args.allow_rollback))
    except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"DeepSeek lineage: {error}\n")


if __name__ == "__main__":
    main()
