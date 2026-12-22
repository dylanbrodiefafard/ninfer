"""Identity, time and memory of one run.sh unit, from its manifest and tonight's measured rates."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEWS = HERE.parent / "news-score"
sys.path.insert(0, str(NEWS))

import holdout  # noqa: E402
from c3panel import panel_identity, partition, read_groups  # noqa: E402

# Rows of all arms per second and layer, after LOAD_S seconds to load a layer. From the first-prompt
# runs of 2026-12-21: 61,900 rows x 4 arms took 101 s per encoder layer on an R9700, and 109,092
# rows x 4 arms about 120 s on the RTX 5090.
RATE = {"pair": 3000, "cuda": 4300}
LOAD_S = 20
KIB_PER_ROW = 50  # Host memory that c3fwd holds for each row of each arm.
BASE_GIB = 25  # Checkpoint pages, decoders and a 10 GiB reserve.
DECODER_TAIL = 128


def layer_rows(group):
    tail = sum(c["length"] - group["prompt_length"] for c in group["continuations"])
    first = DECODER_TAIL if group["replay"] else group["prompt_length"]
    return group["prompt_length"] + tail, first + tail


def arm_list(path):
    spec = json.loads(path.read_text())
    # `null` repeats `full` as a noise check. An arms file can leave it out: no verdict reads it.
    noise = ["null"] if spec.get("null", True) else []
    return ",".join(["full", *noise, "packed", *spec.get("builtin", []), *spec["arms"]])


def unit(args):
    holdout.check(args.manifest, args.groups)
    selected = read_groups(args.manifest, args.groups)
    shards = partition(selected, 2 if args.cards == "pair" else 1)
    arms = len(args.arms.split(","))
    seconds = max(
        20 * sum(LOAD_S + arms * sum(rows) / RATE[args.cards] for rows in totals)
        for totals in ([*zip(*(layer_rows(g) for _, g in shard), strict=True)] for shard in shards)
    )
    held = sum(layer_rows(g)[0] for _, g in selected) * arms * KIB_PER_ROW / 2**20
    digest = hashlib.sha256(panel_identity(selected).encode())
    digest.update(args.arms.encode())
    programs = [
        HERE / "forward.py",
        HERE / "vq4.py",
        NEWS / "c3fwd.py",
        NEWS / "c3panel.py",
        NEWS / "integrity.py",
    ]
    for path in [*programs, args.arms_file]:
        digest.update(path.read_bytes())
    print(digest.hexdigest()[:16], math.ceil(seconds / 60), math.ceil(BASE_GIB + held))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("arms").add_argument("file", type=Path)
    one = commands.add_parser("unit")
    one.add_argument("--manifest", type=Path, required=True)
    one.add_argument("--groups", required=True)
    one.add_argument("--arms", required=True)
    one.add_argument("--cards", choices=tuple(RATE), required=True)
    one.add_argument("--arms-file", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "arms":
        print(arm_list(args.file))
    else:
        unit(args)


if __name__ == "__main__":
    main()
