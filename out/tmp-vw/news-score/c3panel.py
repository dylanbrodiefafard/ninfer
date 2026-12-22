"""Numeric manifest planning shared by the forward, launcher and calibration gate."""

import argparse
import hashlib
import json
from pathlib import Path


def read_groups(manifest, prefixes):
    prefixes = tuple(filter(None, prefixes.split(",")))
    groups = json.loads(manifest.read_text())["groups"]
    if len({g["name"] for g in groups}) != len(groups):
        raise ValueError("duplicate manifest group")
    selected = [
        (i, group)
        for i, group in enumerate(groups)
        if not prefixes or group["name"].startswith(prefixes)
    ]
    if not selected:
        raise ValueError("no matching context groups")
    return selected


def group_tokens(group):
    prompt = group["prompt_length"]
    return prompt + sum(c["length"] - prompt for c in group["continuations"])


def partition(groups, count):
    """Largest groups first, on the lightest shard; all ties use original order."""
    if not 1 <= count <= len(groups):
        raise ValueError("need at least one whole group per shard")
    loads = [0] * count
    owners = {}
    for i, group in sorted(groups, key=lambda entry: (-group_tokens(entry[1]), entry[0])):
        shard = min(range(count), key=lambda slot: (loads[slot], slot))
        loads[shard] += group_tokens(group)
        owners[i] = shard
    return [[(i, g) for i, g in groups if owners[i] == shard] for shard in range(count)]


def stream_specs(group):
    size = group["prompt_length"]
    yield group["name"], group["prompt"], 0, size, group.get("probes", []), None
    for c in group["continuations"]:
        yield c["name"], c["path"], size, c["length"], c["probes"], c.get("served", {})


def probe_key(seq, probe):
    return f"{probe.get('source_seq', seq)}@{probe['pos']}"


def panel_probes(selected):
    """Preserve manifest order, including groups with no decision probes."""
    groups, sequences, keys = {}, set(), set()
    for _, group in selected:
        name = group["name"]
        if name in groups:
            raise ValueError("duplicate group")
        groups[name] = probes = {}
        for seq, _, lo, hi, entries, served in stream_specs(group):
            if seq in sequences:
                raise ValueError("duplicate sequence name")
            sequences.add(seq)
            for p in entries:
                pos = p["pos"]
                key = probe_key(seq, p)
                if not lo <= pos < hi or key in keys:
                    raise ValueError("out-of-range or duplicate probe")
                keys.add(key)
                meta = dict(p, group=name, seq=p.get("source_seq", seq))
                if served is not None:
                    meta["served"] = served.get(str(pos))
                probes[key] = meta
    return groups


def panel_identity(selected):
    """Bind reports to the selected manifest, probe order and contents of its token files."""
    digest = hashlib.sha256()
    inputs = sorted({path for _, group in selected for _, path, *_ in stream_specs(group)})
    digest.update(json.dumps([g for _, g in selected], sort_keys=True).encode())
    for path in inputs:
        with open(path, "rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def parse_shard(value):
    try:
        slot, count = map(int, value.split("/"))
        if 0 <= slot < count:
            return slot, count
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected zero-based i/n with 0 <= i < n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--manifest", type=Path, required=True)
    plan.add_argument("--groups", default="")
    plan.add_argument("--count", type=int, required=True)
    args = parser.parse_args()
    for i, entries in enumerate(partition(read_groups(args.manifest, args.groups), args.count)):
        print(
            f"shard {i}/{args.count}: {len(entries)} groups, "
            f"{sum(group_tokens(g) for _, g in entries)} tokens"
        )


if __name__ == "__main__":
    main()
