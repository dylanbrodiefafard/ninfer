"""A list without VQ4B6 in the down planes, made from a finished list. Every gate/up plane stays.

A down plane below 3 bits becomes IQ1_M. Whole layers take 03u4n's own down codec instead, those with the most
coding traffic for each extra byte first, until at most WORSE of the coding router share is on experts with more
weight error than in 03u4n. Layers 38 and 39 always do. Then the experts whose removal costs the least by the list's
own objective, for each byte, leave until the size fits.

usage: spare.py LIST OUT BYTES --routes COLLECTION...
"""

import argparse
from pathlib import Path

import arms
import numpy as np

WORSE = 0.10
LAST = range(38, arms.LAYERS)  # Next to the output: no plane may be worse than in 03u4n.


def place(record):
    return tuple(map(int, record.split(":")))


def value(plan, shares):
    """The pooled router share that `arms.py final` used for this list."""
    known = {n: w for n, w in plan["weights"].items() if n in shares}
    return arms.combine(shares, known, lambda a, b: (a + b) / 2)


def without_vq4_downs(pack, plan, shares, limit, worse=WORSE):
    """The new list and a summary. `shares` needs `turn` beside the workloads."""
    size = arms.extents(arms.CODECS)
    error = arms.plane_errors(arms.CODECS)
    index = arms.CODECS.index
    native = [pack.pairs[layer][1] for layer in range(arms.LAYERS)]
    low = [r for r, (_, down) in plan["codecs"].items() if down != "mxb3"]
    coding = np.nanmean(shares["code"], axis=0)
    codecs, own = dict(plan["codecs"]), set(LAST)

    def bytes_of(pair):
        return int(size[0, index(pair[0])] + size[1, index(pair[1])])

    def set_downs():
        for record in low:
            layer = place(record)[0]
            codecs[record] = [codecs[record][0], native[layer] if layer in own else "iq1_m"]

    def worse_part():
        return arms.worse_share(pack, plan | {"codecs": codecs}, shares["code"])[1]

    set_downs()
    gain = {}
    for layer in set(range(arms.LAYERS)) - own:
        extra = size[1, index(native[layer])] - size[1, index("iq1_m")]
        if extra > 0:
            records = [r for r in low if place(r)[0] == layer]
            gain[layer] = sum(coding[place(r)] for r in records) / (len(records) * extra)
    for layer in sorted(gain, key=gain.get, reverse=True):
        if worse_part() <= worse:
            break
        own.add(layer)
        set_downs()

    share, spent = value(plan, shares), sum(map(bytes_of, codecs.values()))
    spent += len(plan["mxfp4"]) * bytes_of(("mxfp4", "mxfp4"))

    def harm(record):
        gate, down = codecs[record]
        stored = 2 * error[0, index(gate)] + error[1, index(down)]
        return share[place(record)] * (3 * plan["drop_error"] - stored) / bytes_of(codecs[record])

    protected = pack.native
    dropped = []
    for record in sorted((r for r in low if not protected[place(r)]), key=harm):
        if spent <= limit:
            break
        spent -= bytes_of(codecs.pop(record))
        dropped.append(record)
    # An expert that leaves takes its share out of the worse part, so the limit still holds.
    out = plan | {"codecs": codecs}
    summary = {"own_down_layers": sorted(own), "dropped": dropped, "bytes": spent, "worse": worse_part()}  # fmt: skip
    return out, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)  # fmt: skip
    parser.add_argument("list", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("bytes", type=int)
    parser.add_argument("--routes", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    plan = arms.read_json(args.list)
    arms.ERROR.update(plan["inputs"]["errors"])
    shares = arms.all_shares(args.routes, plan["inputs"]["control"])
    shares["turn"] = arms.turn_shares(args.routes)
    out, summary = without_vq4_downs(arms.Pack(), plan, shares, args.bytes)
    out["inputs"] = plan["inputs"] | {"spare": {"from": str(args.list.resolve()), **summary}}
    args.out.write_text(arms.list_text(out))
    print(f"{args.out.name}: {summary['bytes'] / 1e9:.3f} GB, {len(summary['dropped'])} experts dropped,",
          f"{summary['worse']:.2%} of coding on worse experts, own down codec in {summary['own_down_layers']}")  # fmt: skip


if __name__ == "__main__":
    main()
