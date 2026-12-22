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
# Production lines: deepseek-main, and the candidates that extend it until the line advances.
RELEASE_LINES = (
    "deepseek-main",
    "deepseek-main-next",
    "deepseek-main-cand1222",
    "deepseek-1214-c4-server",
    "deepseek-1214-c4-vq4",
    "deepseek-1214-c4-v7",
    "deepseek-1214-c4-v8",
    "deepseek-1214-c4-v9",
    "deepseek-1214-c4-v9k",
    "deepseek-1214-next-fault-type",
    "deepseek-1214-placement-counts",
    "deepseek-1214-release-next",
    "deepseek-1214-release-mailbox",
)
FIRST_RELEASE = (LEGACY_REVISION, "839e7ab0fe68cc067ed3d8bfe969026759245396")
LEGACY_INCIDENT = Path(
    "max-1214-protected-03u4n/2026-12-21T145527.358993574Z-9ed34711781c/manifest.json"
)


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
                path = start / "manifest.json"
                record = json.loads(path.read_text())
            except FileNotFoundError:
                continue
            if record.get("ready_time_utc"):
                manifests.append((record["start_time_utc"], record["source_revision"], False))
            elif (
                path.relative_to(incidents) == LEGACY_INCIDENT
                and record["server_sha256"] == LEGACY_SHA
            ):
                # This specific pre-lineage deployment was observed listening and serving.
                manifests.append((record["start_time_utc"], LEGACY_REVISION, True))
    if not manifests:
        return None, True
    _, revision, bootstrap = max(manifests)
    return revision, bootstrap


def verify(checkout, incidents, revision, allow_rollback):
    def commit(value):
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{9,40}", value):
            raise ValueError(f"invalid source revision: {value!r}")
        return git(checkout, "rev-parse", "--verify", f"{value}^{{commit}}")

    candidate = commit(revision)
    previous, bootstrap = last_revision(incidents)
    required = tuple(map(commit, FIRST_RELEASE if bootstrap else (previous,)))
    statuses = [
        subprocess.run(
            ["git", "-C", checkout, "merge-base", "--is-ancestor", candidate, f"refs/heads/{line}"],
            check=False,
        ).returncode
        for line in RELEASE_LINES
    ]
    if any(status not in (0, 1) for status in statuses):
        raise ValueError("cannot inspect the production line ancestry")
    off_main = 0 not in statuses
    lost = git(checkout, "log", "--oneline", *required, "--not", candidate)
    if off_main:
        print(f"Source {candidate} is not on {' or '.join(RELEASE_LINES)}", file=sys.stderr)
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
