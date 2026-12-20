"""Write the proof 2 target map for a record swap and assert the transitions it exercises.

Proof 2 compares a target-map swap from a sealed base with an independent full pack of the
derived freeze, byte for byte. The map must exercise every route the swap writes, so this
script refuses to write one that lacks any of them:
- a cal1 core IQ record turned native (fresh native, core stays IQ in the core plane);
- an extra IQ record turned native (fresh native, IQ plane loses a record);
- a pruned record turned native (fresh native, new router row);
- pruned records turned IQ (fresh IQ encode with the donor's importance rows);
- an extra IQ record dropped (IQ plane deletion);
- a layer whose router bucket crosses between 224 and 320 rows.
In every plane a changed record leaves or enters (a layer's extra IQ plane or its native plane),
copied records of that plane must sit below and above it, so that copied slices bracket every
insertion and deletion. Records are picked deterministically from the lowest eligible layer and
ID.
"""

import argparse
import json
from pathlib import Path

from tools.artifact.container import Artifact
from tools.convert.deepseek_v4_1_flash.profiles import core_keep, read_native_keep, router_stride
from tools.convert.deepseek_v4_1_flash.swap_1214_delta import apply_target_map, record_states


def frozen(step1):
    return json.loads((step1 / "freeze.json").read_bytes())["ordered_keep"], read_native_keep(
        step1 / "native.json"
    )


def planes(core, keep, native, layer):
    """Return the layer's per-record payload planes: extra IQ records and native records."""
    return dict(
        iq=sorted(set(keep[layer]) - set(core[layer]) - set(native[layer])),
        native=list(native[layer]),
    )


def touched(core, layer, expert, before, after):
    """Return the planes a record leaves or enters; core IQ records live in the cal1 core."""
    extra = expert not in core[layer]
    return {
        plane
        for state in (before, after)
        for plane in (
            ("iq",) if state == "iq" and extra else ("native",) if state == "native" else ()
        )
    }


def bracketed(core, keep, native, layer, changes):
    """Return whether copied records of each touched plane bracket every change in `layer`.

    `changes` maps each changed expert of the layer to its (before, after) states.
    """
    base = planes(core, keep, native, layer)
    for expert, (before, after) in changes.items():
        for plane in touched(core, layer, expert, before, after):
            copied = [e for e in base[plane] if e not in changes]
            if not copied or not min(copied) < expert < max(copied):
                return False
    return True


def select(core, keep, native, donor_keep, donor_native):
    """Return {"layer:expert": state} covering every swap route, one layer per route."""
    used, targets = set(), {}

    def state(layer, expert):
        if expert not in keep[layer]:
            return "dropped"
        return "native" if expert in native[layer] else "iq"

    def pick(after, count, candidates):
        for layer in range(len(keep)):
            if layer in used:
                continue
            chosen = {}
            for expert in candidates(layer):
                trial = chosen | {expert: (state(layer, expert), after)}
                if bracketed(core, keep, native, layer, trial):
                    chosen = trial
                if len(chosen) == count:
                    used.add(layer)
                    targets.update({f"{layer}:{e}": after for e in chosen})
                    return
        raise ValueError(f"no layer offers {count} bracketed record(s) for {after}")

    def extra_iq(layer):
        return planes(core, keep, native, layer)["iq"]

    pick("native", 1, lambda layer: [e for e in core[layer] if e not in native[layer]])
    pick("native", 1, extra_iq)
    pick("native", 1, lambda layer: [e for e in range(384) if e not in keep[layer]])
    pick(
        "iq",
        2,
        lambda layer: [
            e for e in donor_keep[layer] if e not in donor_native[layer] and e not in keep[layer]
        ],
    )
    pick("dropped", 1, extra_iq)
    # Cross a bucket by dropping just enough interior extra IQ records from the narrowest wide
    # layer; its lowest and highest extra IQ records stay and bracket the drops.
    wide = [
        (len(ids) - 224, layer)
        for layer, ids in enumerate(keep)
        if layer not in used and router_stride(len(ids)) != router_stride(224)
    ]
    excess, layer = min(wide)
    drops = extra_iq(layer)[1:-1][-excess:]
    if len(drops) != excess:
        raise ValueError(f"layer {layer} cannot drop {excess} interior extra IQ records")
    targets.update({f"{layer}:{e}": "dropped" for e in drops})
    return targets


def check_coverage(core, keep, native, targets):
    """Raise unless the map exercises every route and bracketing the module docstring lists."""
    new_keep, new_native = apply_target_map(core, keep, native, targets)
    old = record_states(core, keep, native)
    new = record_states(core, new_keep, new_native)
    routes, changes = set(), {}
    for key in targets:
        layer, expert = map(int, key.split(":"))
        before, after = old.get((layer, expert), "dropped"), new.get((layer, expert), "dropped")
        role = "core" if expert in core[layer] else "extra"
        routes.add((role if before == "iq" else "", before, after))
        changes.setdefault(layer, {})[expert] = (before, after)
    for layer, changed in changes.items():
        if not bracketed(core, keep, native, layer, changed):
            raise ValueError(f"layer {layer}: a change has no copied slice on both sides")
    required = {
        ("core", "iq", "native"),
        ("extra", "iq", "native"),
        ("", "dropped", "native"),
        ("", "dropped", "iq"),
        ("extra", "iq", "dropped"),
    }
    if missing := required - routes:
        raise ValueError(f"map misses routes {sorted(missing)}")
    crossings = [
        layer
        for layer, (ids, new_ids) in enumerate(zip(keep, new_keep, strict=True))
        if router_stride(len(ids)) != router_stride(len(new_ids))
    ]
    if not crossings:
        raise ValueError("map crosses no router bucket")
    return dict(routes=sorted(map(list, routes)), bucket_crossings=crossings, records=len(targets))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cal1-base", required=True, type=Path)
    parser.add_argument("--base-step1", required=True, type=Path, help="swap base's step 1")
    parser.add_argument("--donor-step1", required=True, type=Path, help="collection's step 1")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with Artifact.open(args.cal1_base) as cal1:
        core = core_keep(cal1)
    keep, native = frozen(args.base_step1)
    targets = select(core, keep, native, *frozen(args.donor_step1))
    coverage = check_coverage(core, keep, native, targets)
    with args.out.open("x") as stream:
        json.dump(dict(sorted(targets.items())), stream, indent=1)
    print(json.dumps(coverage))


if __name__ == "__main__":
    main()
