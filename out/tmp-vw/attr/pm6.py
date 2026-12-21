"""Paired layer and route diagnostics with a measured W0 -> raises -> B intervention."""

import argparse
import os
import time
from pathlib import Path

import addback
import attr
import bank as B
import numpy as np
import seqs
import torch
from pm6_panel import ROOT, load, publish

import core
from tools.convert.deepseek_v4_1_flash.profiles import core_keep

PACKS = Path(__file__).resolve().parents[6] / "models/deepseek-1214-packs"
B_RUN = PACKS / "max-1214-protected-03u4n"
W0_RUN = PACKS / "max-1214-protected-03n"
RAISES = {(19, 130), (37, 16), (38, 215), (38, 319)}
DROPS = {(21, 38), (22, 297), (24, 289), (28, 68), (31, 3), (31, 189), (33, 288)}
ARMS = ("full", "cal1", "b", "w0", "raises")
FIELDS = ("X", "pre", "ids", "weights")


def stamp(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def inventory():
    """Check the sealed scope of the B/W0 difference without reading weight payloads."""
    left, right = [load(p / "step2/swap-receipt.json") for p in (W0_RUN, B_RUN)]
    for run, seal in ((W0_RUN, left), (B_RUN, right)):
        if stamp(run / "step2/superset.ninfer") != seal["output_identity"]:
            raise ValueError("packed artifact stamp differs from swap receipt")
    for arm in ("u4n-decomp", "cal1-u4n"):
        config = load(ROOT / "arms" / arm / "config.json")
        if config["superset"] != right["output_identity"]:
            raise ValueError("B artifact does not bind both screen profiles")
    changes = {(r["layer"], r["expert"]): r for r in right["changed_records"]}
    if (
        set(changes) != RAISES | DROPS
        or any(changes[k]["new"] != "native" for k in RAISES)
        or any(changes[k]["new"] != "dropped" for k in DROPS)
    ):
        raise ValueError("unexpected swap receipt record inventory")
    a, b = (seal["object_sha256"] for seal in (left, right))
    changed_layers = {layer for layer, _ in changes}
    for name in a.keys() | b.keys():
        if a.get(name) == b.get(name):
            continue
        fields = name.split("/")
        if (
            fields[:2] != ["text", "layers"]
            or int(fields[2]) not in changed_layers
            or fields[3:5] not in (["router", "decomp"], ["routed_experts", "decomp_extra"])
        ):
            raise ValueError("weight delta outside the expanded records/router")
    return changes


def branch_end(shared, sequence, layer, chunk):
    first, replay = attr.rows_at(sequence, layer)
    start = first or replay
    return start + max(0, (shared - start) // chunk) * chunk


def rms_gap(full, other):
    f = full.float()
    return ((f - other.float()).square().mean() / f.square().mean().clamp_min(1e-20)).sqrt().item()


def route_stats(full, other):
    """Return per-record route exposure and missed full gate mass (nats are measured at the head)."""
    ids, weights = full
    oi, ow = other
    matched = (ids[:, :, None] == oi[:, None, :]).any(dim=-1)
    stats = {}
    for row_ids, row_weights, key in (
        (ids, weights, "full"),
        (oi, ow, "arm"),
        (ids, weights * ~matched, "miss"),
    ):
        for expert in row_ids.unique().tolist():
            mask = row_ids == expert
            score = row_weights[mask].sum().item() / len(ids)
            if score:
                stats.setdefault(expert, {})[key] = score
    return stats


def compare(taps, policies, layer):
    full = taps["full"]
    result = {}
    for arm, (x, pre, ids, weights) in taps.items():
        if arm == "full":
            continue
        routes = route_stats(full[2:], (ids, weights))
        policy = policies[arm]
        for expert, r in routes.items():
            r["kind"] = policy.kind(expert) if expert in policy.allowed else "pruned"
        result[arm] = {
            "residual_rel_rms": rms_gap(full[0], x),
            "premix_rel_rms": rms_gap(full[1], pre),
            "missed_route_mass": sum(r.get("miss", 0) for r in routes.values()),
            "records": routes,
        }
    return {"layer": layer, "arms": result}


def run(base, chunk):
    start = time.monotonic()
    changes = inventory()
    changed_layers = {layer for layer, _ in changes}
    first_change = min(changed_layers)
    first_drop = min(layer for layer, _ in DROPS)
    raised = addback.parse("raises=" + "+".join(f"{layer}:{e}" for layer, e in sorted(RAISES)))[0]
    sequences = seqs.load(["loop", "control"], manifest=base / "panel.json")
    loop, control = sequences
    pair_ids = [s.ids() for s in sequences]
    common = min(map(len, pair_ids))
    different = np.flatnonzero(pair_ids[0][:common] != pair_ids[1][:common])
    shared = int(different[0]) if len(different) else common
    prompt_length = loop.replay_start + seqs.WINDOW
    if not (shared >= prompt_length and loop.replay_start == control.replay_start):
        raise ValueError("pair does not have the same replay prompt")
    if any(
        any(ids[p["pos"] + 1] != p["target"] for p in s.probes)
        for s, ids in zip(sequences, pair_ids, strict=True)
    ):
        raise ValueError("target mismatch")
    probes = [torch.as_tensor(s.probe_rows()) for s in sequences]
    layers = [[], []]
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with B.Model(device, run=B_RUN) as b, B.Model(device, run=W0_RUN) as w0, torch.no_grad():
        cal = core_keep(b.artifact)
        for layer, (old, new) in enumerate(zip(w0.keep, b.keep, strict=True)):
            old_native, new_native = w0.natives[layer], b.natives[layer]
            raises = {e for j, e in RAISES if j == layer}
            drops = {e for j, e in DROPS if j == layer}
            if (
                new_native != old_native | raises
                or old_native & raises
                or set(old) - set(new) != drops
                or not set(new) - set(old) <= raises
                or not set(cal[layer]) <= set(new) & set(old)
            ):
                raise ValueError("bound model does not match the intervention")
        states = {}
        for i, (s, ids) in enumerate(zip(sequences, pair_ids, strict=True)):
            pre = torch.zeros(s.length, B.ref.HC)
            pre[:, 0] = 1
            for arm, packed in (("b", True), ("full", False)):
                x = b.embedding(ids, packed).cpu()[:, None, :].expand(-1, B.ref.HC, -1).contiguous()
                states[arm, i] = (x, pre, core.State())
            states["cal1", i] = states["b", i]
        for layer in range(B.ref.N_LAYERS):
            tick = time.monotonic()
            bank = b.bank(layer)
            wbank = w0.bank(layer) if layer in changed_layers else bank
            wbank.src_bank = bank.src_bank
            # The raises counterfactual uses the source reader; bind it to B's actual MXFP4.
            for expert in sorted(e for j, e in RAISES if j == layer):
                native, source = bank.expert(expert, "native"), bank.expert(expert, "src")
                if not all(torch.equal(a, b) for a, b in zip(native, source, strict=True)):
                    raise ValueError(f"native/source disagreement at {layer}:{expert}")
                del native, source
            policies = {
                "b": b.packed_policy(layer),
                "cal1": core.Policy(allowed=frozenset(cal[layer])),
                "full": b.full_policy(layer),
                "w0": w0.packed_policy(layer),
                "raises": raised.policy(w0, layer),
            }
            # Receipt-equal weights share the B trajectory before the first edit. The raises
            # arm then follows B until the first drop, at which point it forks with W0 inventory.
            aliases = {}
            if layer < first_change:
                aliases["w0"] = "b"
            if layer < first_drop:
                aliases["raises"] = "b"
            if layer in (first_change, first_drop):
                arm = "w0" if layer == first_change else "raises"
                for i in range(2):
                    states[arm, i] = states["b", i]
            eng = [
                b.engram_rows(layer, s.path, s.length).cpu()
                if layer in B.ref.ENGRAM_LAYERS
                else None
                for s in sequences
            ]
            taps = [{}, {}]
            for arm in ARMS:
                if arm in aliases:
                    for i in range(2):
                        taps[i][arm] = taps[i][aliases[arm]]
                    continue
                donor = None
                for i, s in enumerate(sequences):
                    first, replay = attr.rows_at(s, layer)
                    end = branch_end(shared, s, layer, chunk)
                    reuse = (end, donor) if i and (first or replay) < end < s.length else None
                    x, pre, state = states.pop((arm, i))
                    out = core.layer(
                        wbank if arm in ("w0", "raises") else bank,
                        policies[arm],
                        x,
                        pre,
                        addback.state_to(state, device),
                        first_position=first,
                        replay_start=replay,
                        engram=eng[i],
                        chunk=chunk,
                        fields=FIELDS,
                        out_device="cpu",
                        shared_prefix=reuse,
                    )
                    if i == 0:
                        donor = out
                    states[arm, i] = addback.pack(out, host=True)
                    at = (
                        probes[i]
                        if layer >= B.ref.DECODER_FIRST_LAYER
                        else probes[i] + s.replay_start
                    )
                    taps[i][arm] = tuple(getattr(out, key)[at] for key in FIELDS)
                    del out, x, pre, state
                del donor
            for i in range(2):
                layers[i].append(compare(taps[i], policies, layer))
            del bank, wbank, taps, eng
            torch.cuda.empty_cache()
            print(f"layer {layer:02d}: {time.monotonic() - tick:.1f}s", flush=True)
        heads = {"full": b.head(False), "b": b.head(True)}
        values = {}
        for i, s in enumerate(sequences):
            targets = torch.tensor([p["target"] for p in s.probes], device=device)
            at = torch.arange(len(targets), device=device)
            terms = {}
            for arm in ARMS:
                x, pre, _ = states[arm, i]
                terms[arm] = attr.head_terms(
                    x[probes[i]].to(device),
                    pre[probes[i]].to(device),
                    at,
                    targets,
                    *heads["full" if arm == "full" else "b"],
                ).tolist()
            values[s.name] = {"terms": terms, "layers": layers[i]}
    publish(
        base / "result.json",
        {"seconds": time.monotonic() - start, "metrics": ["tc", "eos", "target"], "values": values},
    )


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("context", type=int, nargs="?", choices=(6, 7, 8))
    p.add_argument("--inventory", action="store_true")
    args = p.parse_args()
    if args.inventory:
        inventory()
        print("B/W0 sealed inventory: four raises, seven drops")
    elif args.context is not None:
        run(ROOT / "analysis/pm6" / f"c{args.context}", 2048)
    else:
        p.error("context or --inventory required")


if __name__ == "__main__":
    main()
