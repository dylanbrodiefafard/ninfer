"""Paired layer and route diagnostics with a measured W0 -> raises -> B intervention."""

import argparse
import os
import time

import addback
import attr
import bank as B
import numpy as np
import seqs
import torch
from pm6_plan import (
    ARMS,
    B_RUN,
    BASE,
    CHUNK_ROWS,
    COHORTS,
    DROPS,
    GIB,
    KL,
    METRICS,
    ORDER,
    RAISES,
    ROOT,
    SNAPSHOT_TEMP,
    SNAPSHOT_VERSION,
    W0_RUN,
    WINDOW,
    checkpoint_info,
    checkpoint_path,
    discard_checkpoints,
    load,
    panel_input,
    publish,
    stamp,
    weights_binding,
)

import core
from tools.convert.deepseek_v4_1_flash.profiles import core_keep

FIELDS = ("X", "pre", "ids", "weights")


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


def embedding(model, ids, packed, chunk):
    result = torch.empty((len(ids), B.ref.HC, B.ref.DIM), dtype=torch.bfloat16, device="cpu")
    for lo, hi in core.chunks(0, len(ids), chunk):
        result[lo:hi].copy_(model.embedding(ids[lo:hi], packed).cpu()[:, None, :])
    return result


def engram(model, layer, sequence, chunk):
    result = None
    for lo, hi in core.chunks(0, sequence.length, chunk):
        tile = model.engram_rows(layer, sequence.path, sequence.length, lo=lo, hi=hi)
        if result is None:
            result = torch.empty((sequence.length, tile.shape[1]), dtype=tile.dtype, device="cpu")
        result[lo:hi].copy_(tile)
    return result


def device_config():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    return torch.device("cuda")


def raised_policy():
    return addback.parse("raises=" + "+".join(f"{layer}:{e}" for layer, e in sorted(RAISES)))[0]


def bound_core(b, w0):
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
    return cal


def arm_policies(b, w0, cal, raised, layer):
    return {
        "b": b.packed_policy(layer),
        "cal1": core.Policy(allowed=frozenset(cal[layer])),
        "full": b.full_policy(layer),
        "w0": w0.packed_policy(layer),
        "raises": raised.policy(w0, layer),
    }


def verify_raised_records(bank, layer):
    # The counterfactual reads the source copy, not B's packed native record.
    for expert in sorted(e for j, e in RAISES if j == layer):
        native, source = bank.expert(expert, "native"), bank.expert(expert, "src")
        if not all(torch.equal(a, b) for a, b in zip(native, source, strict=True)):
            raise ValueError(f"native/source disagreement at {layer}:{expert}")


def forward_kl(full_logp, arm_logp):
    """Full-vocabulary D_KL(p_full || p_arm), in nats per teacher-forced position."""
    return (full_logp.exp() * (full_logp - arm_logp)).sum(dim=-1)


def fit(rows):
    """Load and exercise the five real arm bindings at the heaviest resident bank shape."""
    inventory()
    device = device_config()
    # Layer 38 has the heaviest simultaneous B + W0 encoded resident banks and two raises.
    layer = 38
    tile = min(CHUNK_ROWS, rows)
    with B.Model(device, run=B_RUN) as b, B.Model(device, run=W0_RUN) as w0, torch.no_grad():
        cal = bound_core(b, w0)
        bank, wbank = b.bank(layer), w0.bank(layer)
        bank.load_source(range(B.SOURCE_EXPERTS))
        wbank.src_bank = bank.src_bank
        verify_raised_records(bank, layer)
        policies = arm_policies(b, w0, cal, raised_policy(), layer)
        # Exercise a late query tile against the longest compressed state. Reserve additional
        # space for long-layer staging (phase-1 lists/cats, Engram, indexer and allocator slack).
        state = core.State(
            main=torch.zeros((rows, B.ref.HEAD_DIM), device=device),
            selected=torch.zeros((tile, B.ref.INDEX_TOPK), dtype=torch.int32, device=device),
        )
        reserve = torch.empty(4 * GIB, dtype=torch.uint8, device=device).zero_()
        pre = torch.zeros((tile, B.ref.HC), device=device)
        pre[:, 0] = 1
        ids = np.zeros(tile, dtype=np.int64)
        probes = {}
        for arm in ARMS:
            x = b.embedding(ids, arm != "full")[:, None, :].expand(-1, B.ref.HC, -1)
            out = core.layer(
                wbank if arm in ("w0", "raises") else bank,
                policies[arm],
                x,
                pre,
                state,
                first_position=rows - tile,
                fields=("X", "pre"),
                chunk=tile,
            )
            probes[arm] = (out.X[-WINDOW:].clone(), out.pre[-WINDOW:].clone())
            torch.cuda.synchronize()
            print(f"fit: {arm} layer loaded and executed", flush=True)
        del bank, wbank, out, x, state, reserve
        torch.cuda.empty_cache()
        heads = {packed: b.head(packed) for packed in (False, True)}
        for arm in ARMS:
            logits = attr.head_logits(*probes[arm], *heads[arm != "full"])
            if not torch.isfinite(logits).all().item():
                raise ValueError(f"fit: nonfinite {arm} head")
        print(f"fit: all heads checked; peak {torch.cuda.max_memory_allocated() / GIB:.2f} GiB")


def save_checkpoint(base, binding, end, layers, states, seconds):
    # The old image remains readable until the new file and its binding are published.
    path = checkpoint_path(base, end)
    tmp = base / SNAPSHOT_TEMP
    snapshot = {
        "states": {k: (x, pre, vars(state)) for k, (x, pre, state) in states.items()},
        "layers": layers,
        "seconds": seconds,
    }
    with tmp.open("wb") as stream:
        torch.save(snapshot, stream)
        stream.flush()
        os.fdatasync(stream.fileno())
    tmp.replace(path)
    publish(
        base / "checkpoint.json",
        {
            "version": SNAPSHOT_VERSION,
            "binding": binding,
            "next_layer": end,
            "image": stamp(path),
        },
    )
    discard_checkpoints(base, keep=end)


def restore_checkpoint(base, saved):
    frontier = saved["next_layer"]
    image = torch.load(
        checkpoint_path(base, frontier), map_location="cpu", mmap=True, weights_only=True
    )
    layers = image["layers"]
    if len(layers) != len(COHORTS) or any(len(trace) != frontier for trace in layers):
        raise ValueError("checkpoint trace does not match its layer frontier")
    states = {
        key: (x, pre, core.State(**state)) for key, (x, pre, state) in image["states"].items()
    }
    return states, layers, image["seconds"]


def run(base, chunk, first_layer, end_layer):
    start = time.monotonic()
    panel, _ = panel_input(base)
    binding = {"panel": panel, "weights": weights_binding()}
    saved = checkpoint_info(base, binding)
    if first_layer != (saved["next_layer"] if saved else 0):
        raise ValueError("worker start does not match the bound checkpoint frontier")
    changes = inventory()
    changed_layers = {layer for layer, _ in changes}
    first_change = min(changed_layers)
    first_drop = min(layer for layer, _ in DROPS)
    raised = raised_policy()
    sequences = seqs.load(COHORTS, manifest=base / "panel.json")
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
    states, layers, elapsed = restore_checkpoint(base, saved) if saved else ({}, [[], []], 0.0)
    device = device_config()
    with B.Model(device, run=B_RUN) as b, B.Model(device, run=W0_RUN) as w0, torch.no_grad():
        cal = bound_core(b, w0)
        if saved is None:
            for i, (s, ids) in enumerate(zip(sequences, pair_ids, strict=True)):
                pre = torch.zeros(s.length, B.ref.HC)
                pre[:, 0] = 1
                for arm, packed in (("b", True), ("full", False)):
                    states[arm, i] = (embedding(b, ids, packed, chunk), pre, core.State())
                states["cal1", i] = states["b", i]
        for layer in range(first_layer, end_layer):
            tick = time.monotonic()
            bank = b.bank(layer)
            wbank = w0.bank(layer) if layer in changed_layers else bank
            wbank.src_bank = bank.src_bank
            verify_raised_records(bank, layer)
            policies = arm_policies(b, w0, cal, raised, layer)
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
                engram(b, layer, s, chunk) if layer in B.ref.ENGRAM_LAYERS else None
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
                        residual_bf16=True,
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
                    del out, x, pre, state, reuse
                del donor
            for i in range(2):
                layers[i].append(compare(taps[i], policies, layer))
            del bank, wbank, taps, eng
            torch.cuda.empty_cache()
            print(f"layer {layer:02d}: {time.monotonic() - tick:.1f}s", flush=True)
        if end_layer != B.ref.N_LAYERS:
            if panel_input(base)[0] != panel or weights_binding() != binding["weights"]:
                raise ValueError("PM6 inputs changed during the run")
            save_checkpoint(
                base, binding, end_layer, layers, states, elapsed + time.monotonic() - start
            )
            return
        heads = {"full": b.head(False), "b": b.head(True)}
        values = {}
        for i, s in enumerate(sequences):
            targets = torch.tensor([p["target"] for p in s.probes], device=device)
            terms, kl = {}, {}
            full_logp = None
            for arm in ARMS:
                x, pre, _ = states[arm, i]
                logits = attr.head_logits(
                    x[probes[i]].to(device),
                    pre[probes[i]].to(device),
                    *heads["full" if arm == "full" else "b"],
                )
                logp = torch.log_softmax(logits, dim=-1, dtype=torch.float64)
                if arm == "full":
                    full_logp = logp
                terms[arm] = attr.logp_terms(torch.log_softmax(logits, dim=-1), targets).tolist()
                kl[arm] = forward_kl(full_logp, logp).tolist()
            values[s.name] = {"terms": terms, KL: kl, "layers": layers[i]}
    if panel_input(base)[0] != panel or weights_binding() != binding["weights"]:
        raise ValueError("PM6 inputs changed during the run")
    publish(
        base / "result.json",
        {
            "seconds": elapsed + time.monotonic() - start,
            "binding": binding,
            "metrics": METRICS,
            "values": values,
        },
    )
    discard_checkpoints(base)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("context", nargs="?", choices=tuple(name for name, _ in ORDER))
    p.add_argument("--layers", nargs=2, type=int, metavar=("FIRST", "END"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--inventory", action="store_true")
    mode.add_argument("--fit", type=int, metavar="LONGEST_ROWS")
    args = p.parse_args()
    if args.context is not None and (args.inventory or args.fit is not None):
        p.error("choose only one mode")
    if (args.layers is None) != (args.context is None):
        p.error("context and --layers must be supplied together")
    if args.inventory:
        inventory()
        print("B/W0 sealed inventory: four raises, seven drops")
    elif args.fit is not None:
        if args.fit < WINDOW:
            p.error("--fit requires at least one probe window")
        fit(args.fit)
    elif args.context is not None:
        first, end = args.layers
        if not 0 <= first < end <= B.ref.N_LAYERS:
            p.error("invalid layer span")
        run(BASE / args.context, CHUNK_ROWS, first, end)
    else:
        p.error("context, --fit, or --inventory required")


if __name__ == "__main__":
    main()
