"""The question of the 56 experts at source precision: what does it cost and bring to store them in 3 bits?

Writes test arms like `arms.py raises`, all from one list, so they need no encoded experts:

  native56  the list as it is
  book56    the same, with the 56 in MXB3 and nothing in exchange: the damage alone
  spend56   the list chosen anew with the 56 in MXB3, at the same byte total and the same limit on decode
            speed, so that their bytes and their time go to whatever is worth most

and the new list itself, for the packer's speed tool.

usage: native56.py ARMS.json NEW.json --base LIST.json [--keep LAYER:EXPERT...]
  The new list uses the inputs saved in LIST. --keep names experts that stay at source precision in every arm.
"""

import argparse
import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import arms


class BookPack(arms.Pack):
    """03u4n, with its proven experts held to 3 bits like the other protected ones, except `keep`."""

    keep = frozenset()

    def classes(self):
        groups = super().classes()
        proven = groups.pop("super") + groups.pop("measured")
        groups["super"] = [r for r in proven if r in self.keep]
        groups["measured"] = []
        groups["turn"] += [r for r in proven if r not in self.keep]
        return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("arms", type=Path)
    parser.add_argument("list", type=Path)
    parser.add_argument("--base", type=Path, required=True, help="the first list")
    parser.add_argument("--keep", nargs="*", default=[])
    args = parser.parse_args()
    base = arms.read_json(args.base)
    inputs = SimpleNamespace(**base["inputs"])
    before = arms.read_json(inputs.stay_near) if inputs.stay_near else None
    settings = inputs.codecs, inputs.total, before, inputs.stay
    pack = BookPack(*settings)
    arms.ERROR.update(inputs.errors)
    arms.COST.update(inputs.cost)
    routes = [Path(x) for x in inputs.routes]
    shares = arms.all_shares(routes, inputs.control) | {"turn": arms.turn_shares(routes)}
    known = {k: w for k, w in inputs.weights.items() if k in shares} | {"turn": inputs.turn}
    reads = arms.traffic(inputs.weights | {"turn": inputs.turn}, routes)

    def choose(pack):
        with contextlib.redirect_stdout(io.StringIO()):
            return arms.final(
                pack, shares, known, inputs.drop_error, inputs.gate_factor, inputs.core, reads,
                inputs.speed_loss, inputs.no_worse, inputs.worse_limit,
            )  # fmt: skip

    again = json.loads(arms.list_text(choose(arms.Pack(*settings))))
    if (again["codecs"], again["mxfp4"]) != (base["codecs"], base["mxfp4"]):
        raise ValueError("the saved inputs do not reproduce the first list")
    BookPack.keep = frozenset(tuple(map(int, r.split(":"))) for r in args.keep)
    lowered = [r for r in base["mxfp4"] if r not in args.keep]
    book = base | {
        "mxfp4": [r for r in base["mxfp4"] if r in args.keep],
        "codecs": base["codecs"] | {r: ["mxb3", "mxb3"] for r in lowered},
    }
    spend = choose(pack)
    if set(spend["mxfp4"]) != set(args.keep):
        raise ValueError("the new list keeps other experts at source precision")
    args.list.write_text(arms.list_text(spend))
    plans = {"native56": base, "book56": book, "spend56": spend}
    spec = arms.raises(pack, plans)
    spec["arms"] = {name.removeprefix("raise-"): arm for name, arm in spec["arms"].items()}
    args.arms.write_text(json.dumps(spec))
    a, b = arms.layout(pack, base), arms.layout(pack, spend)
    changed = ((a != b).any(0) & (a[0] != arms.CODECS.index("mxfp4"))).sum()
    print(f"{len(lowered)} experts to 3 bits; {changed} other experts change")
    for name, plan in plans.items():
        kept = arms.precision(pack, plan) > 0
        codes = arms.layout(pack, plan)
        error = arms.np.array([arms.ERROR.get(c, 0) for c in arms.CODECS])
        damage = kept * (2 * error[codes[0]] + error[codes[1]]) / 3
        cells = []
        for work, halves in shares.items():
            x = arms.np.nanmean(halves, axis=0)
            cells.append(f"{work} {(x * ~kept).sum(1).mean():.2%} {(x * damage).sum(1).mean():.4f}")
        books = int((codes == arms.CODECS.index("mxb3")).all(0).sum())
        sizes = zip(arms.extents(arms.CODECS), codes, strict=True)
        size = sum(part[code][kept].sum() for part, code in sizes)
        print(
            f"{name:9s} {kept.sum()} kept, {books} in 3 bits, {size / 1e9:.3f} GB;",
            "; ".join(cells),
        )


if __name__ == "__main__":
    main()
