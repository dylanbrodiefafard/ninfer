"""Audited diverse intrinsic scan and max-profile quantization-damage screen."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from max_audit_1214 import MASK
from max_confirmation import check_bos, digest
from stage1 import SOURCE, require
from stage1_kl import load_panel
from tools.reference.deepseek_v4_1_flash.measure_forward import Block, LayerWeights, gather_experts
from tools.reference.deepseek_v4_1_flash.measure_math import mm
from tools.reference.deepseek_v4_1_flash.measure_watchdog import note_progress
from tools.reference.deepseek_v4_1_flash.measure_weights import (
    SOURCE_EXPERTS,
    read_keep,
)

from tools.reference.deepseek_v4_1_flash import measure_1214 as base
from tools.reference.deepseek_v4_1_flash.engram import build_compressed_token_map, derive_constants

NATIVE = list(range(SOURCE_EXPERTS))
PANEL_ROWS = 48_000
CHUNK = 4096
TILE = 8192


def panel():
    # The public byte-level vocabulary can identify scripts without materializing any private
    # text. This is a non-Latin proxy, not a claim that every non-English document is detected.
    vocab = json.loads((SOURCE / "tokenizer.json").read_bytes())["model"]["vocab"]
    direct = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    utf8 = dict(
        zip(
            map(chr, direct + list(range(256, 512 - len(direct)))),
            direct + [b for b in range(256) if b not in direct],
            strict=True,
        )
    )
    non_latin = [
        i
        for spelling, i in vocab.items()
        if all(c in utf8 for c in spelling)
        and any(
            0x3040 <= ord(c) <= 0x9FFF or 0x0400 <= ord(c) <= 0x052F or 0x0600 <= ord(c) <= 0x06FF
            for c in bytes(utf8[c] for c in spelling).decode(errors="ignore")
        )
    ]
    delimiter_ids = [vocab[s] for s in ("{", "}", "[", "]", "(", ")", "Ċ", "ĊĊ") if s in vocab]
    options = {}
    remaining = PANEL_ROWS
    for view in ("work", "decomp"):
        sessions, indices, groups = load_panel(view)
        candidates = []
        for s in sessions:
            first, end = np.searchsorted(indices, (s.offset, s.offset + s.length))
            if first == end:
                continue
            group = int(groups[first])
            require(np.all(groups[first:end] == group), "ambiguous holdout family")
            ids = np.fromfile(s.path, dtype="<u4", count=s.length + 1)
            candidates.append((s, group, np.isin(ids, delimiter_ids), np.isin(ids, non_latin)))
        options[view] = candidates
    picked = {name: set() for name in options}
    sessions, readouts = [], []
    offset = 0
    # Reserve before processing results. Select separate families for the diagnostics whenever
    # possible; final release KL excludes these families in both arms.
    for view, stratum in (
        ("work", "delimiters"),
        ("decomp", "delimiters"),
        ("work", "long"),
        ("decomp", "non_latin"),
        ("work", "non_latin"),
    ):
        cap = 20_480 if stratum == "long" else 6144
        cap = min(cap, remaining)
        candidates = []
        for s, group, delimiters, scripts in options[view]:
            if group in picked[view]:
                continue
            length = min(s.length, cap)
            score = (
                (length if length >= 8192 else 0)
                if stratum == "long"
                else int((delimiters if stratum == "delimiters" else scripts)[:length].sum())
            )
            if length and score:
                candidates.append((score, -s.offset, length, group, s))
        if not candidates:
            continue
        _, _, length, group, s = max(candidates, key=lambda row: row[:2])
        picked[view].add(group)
        sessions.append(replace(s, offset=offset, length=length, base=True))
        readouts.append({"view": view, "family": group, "stratum": stratum, "rows": length})
        offset += length
        remaining -= length
    require(all(picked.values()), "confirmation needs both audited views")
    return sessions, {view: sorted(ids) for view, ids in picked.items()}, readouts


def intrinsic(
    route,
    *,
    native_overlay=None,
    protected=None,
    peak=None,
    damage=None,
    iq2=None,
    turn_rows=None,
    sensitivity=None,
):
    """Native ungated down output, and optional same-input encoded record damage on its peak."""
    device, bank = route.x.device, route.block.bank
    offsets = route.offsets.cpu().numpy()
    experts = np.flatnonzero(np.diff(offsets))
    if protected is not None:
        experts = [e for e in experts if e in protected]
    for e in experts:
        native = gather_experts(
            bank, np.array([e]), np.arange(SOURCE_EXPERTS), device, quantized=False
        )
        quant = None
        if damage is not None:
            if e in native_overlay:
                ids = torch.tensor([e], device=device)
                quant = tuple(bank.promoted_expert(p, ids) for p in range(3))
            else:
                quant = gather_experts(
                    bank, np.array([e]), np.arange(SOURCE_EXPERTS), device, quantized=True
                )
        control = None
        for start in range(offsets[e], offsets[e + 1], CHUNK):
            end = min(start + CHUNK, offsets[e + 1])
            take = route.order[start:end] // base.ref.TOP_K
            x = route.x[take][None]

            def down(weights, inp=x):
                g, u, d = weights
                h = base.ref.swiglu(mm(inp, g), mm(inp, u), torch.tanh)
                return mm(route.block.act(h), d).flatten()

            full = down(native)
            value, index = full.abs().max(dim=0)
            if quant is not None:
                packed = down(quant)[index]
                row = torch.stack((value, full[index], packed)).cpu().tolist()
                if row[0] > damage[e][0]:
                    damage[e] = row
            else:
                peak[e] = max(peak[e], value.item())
            if iq2 is not None:
                mask = turn_rows[take]
                if mask.any():
                    if control is None:
                        control = iq2(e, bank)
                    # Same turns and same represented inputs. This is a local weight-damage
                    # counterfactual, not a separately routed teacher-forced model.
                    native_turn = full.reshape(len(take), -1)[mask]
                    low_turn = down(control, x[:, mask]).reshape(native_turn.shape)
                    sensitivity[e] += [
                        float(mask.sum()),
                        float((low_turn - native_turn).square().sum()),
                        float(native_turn.square().sum()),
                    ]


def iq2_bank(path, layer, ids):
    import gguf

    tensors = {t.name: t for t in gguf.GGUFReader(path).tensors}
    codec = gguf.GGMLQuantizationType.IQ2_XS
    block, block_bytes = gguf.GGML_QUANT_SIZES[codec]
    gate_up = (base.ref.DIM, base.ref.INTER)
    down = (base.ref.INTER, base.ref.DIM)
    projections = []
    for part, (k, n) in zip(base.EXPERTS, (gate_up, gate_up, down), strict=True):
        t = tensors[f"blk.{layer}.{part}"]
        if (
            t.tensor_type != codec
            or tuple(t.shape) != (k, n, len(ids), 1)
            or t.data.shape != (1, len(ids), n, k // block * block_bytes)
        ):
            raise ValueError("IQ2 counterfactual does not cover the frozen native IDs")
        # GGUF reverses the dimension order for byte storage; axis 1 is the expert slot.
        projections.append((t.data[0], SimpleNamespace(ne=(k, n), type_name="IQ2_XS")))
    positions = {e: i for i, e in enumerate(ids)}

    def gather(expert, bank):
        slot = positions[expert]
        return tuple(
            bank.decode.gguf(torch.from_numpy(view[slot].copy()).to(bank.device), matrix)
            .bfloat16()
            .transpose(1, 2)
            for view, matrix in projections
        )

    return gather


def compare_head(states, sweep, source, quant, device, turn):
    norm = source.weight("norm.weight", device).float()
    head = source.weight("head.weight", device)
    qhead = quant.dense("output.weight", device, torch.bfloat16)
    qnorm = quant.dense("output_norm.weight", device)
    require(torch.equal(norm, qnorm), "packed output norm differs from the native checkpoint")
    boundaries = [1, 16, 30, 339, 1018, 10699, 128822, 128825]
    result = {"matched_keep_nll": [[] for _ in range(5)], "head_delta": []}
    for s in sweep.sessions:
        tokens = np.fromfile(s.path, dtype="<u4", count=s.length + 1)
        rows = np.flatnonzero(turn[s.path][: s.length])
        for start in range(0, len(rows), 128):
            indices = rows[start : start + 128]
            target = torch.from_numpy(tokens[indices + 1].astype(np.int64)).to(device)
            laws = {}
            head_delta = None
            for variant, weight, n in (("pruned", head, norm), ("promoted", qhead, qnorm)):
                state = states[variant]
                # Read only adjacent runs of needed hidden states; long causal prefixes have
                # already been replayed and do not require vocabulary projection at every row.
                spans = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
                h = torch.cat(
                    [base.head_input(state, s.offset + int(r[0]), len(r), n) for r in spans]
                )
                logits = mm(h, weight.T).float()
                if variant == "pruned":
                    head_delta = (mm(h, qhead[boundaries].T).float() - logits[:, boundaries]).abs()
                    head_delta = head_delta.amax(dim=0).cpu().tolist()
                logp = logits.log_softmax(dim=1)
                require(torch.isfinite(logp).all().item(), "nonfinite head score")
                laws[variant] = logp
            matched = (laws["pruned"] - laws["promoted"]).gather(1, target[:, None])
            matched = matched.squeeze(1).cpu().tolist()
            result["head_delta"].append(head_delta)
            for bit, scores in enumerate(result["matched_keep_nll"]):
                scores.extend(
                    value
                    for i, value in zip(indices, matched, strict=True)
                    if turn[s.path][i] & (1 << bit)
                )
    return result


def spooled_bos(state, offsets):
    """Read session-start rows in sweep order from a settled RAM spool."""
    residual = state.components["residual"].view(torch.bfloat16)
    return residual.view(-1, base.ref.HC * base.ref.DIM)[offsets].float().numpy()


def forward(
    source,
    sessions,
    variants,
    constants,
    *,
    masks=None,
    quant=None,
    protected=None,
    overlays=None,
    turn=None,
    scan=False,
    iq2_dir=None,
):
    """One shared layer bank; each native/quantized stream has independent causal state."""
    device = base.gated_device()
    capacity = base.tile_capacity(SimpleNamespace(chunk=CHUNK, tile=TILE), len(variants))
    peaks = np.zeros((base.ref.N_LAYERS, SOURCE_EXPERTS))
    bos = {v: [] for v in variants}
    damage = np.zeros((*peaks.shape, 3))
    sensitivity = np.zeros_like(damage)
    head = {"matched_keep_nll": [[] for _ in range(5)], "head_delta": []}
    sweeps = list(base.sweeps(sessions, len(variants), 32 * (1 << 30), capacity))
    for sweep in sweeps:
        require(not sweep.disk, "max screen requires RAM backing")
        with torch.inference_mode(), ExitStack() as stack:
            timing = base.Timing(device)
            pages = base.PageReads(stack, timing, 4 * (1 << 30), ())
            ring = base.SpoolRing(stack, device, timing)
            decode = base.ExpertDecode(device)
            states = {v: base.Spool(stack, None, v, ring, sweep.tokens) for v in variants}
            bos_offsets = [s.offset for s in sweep.sessions] if quant else None
            base.initialize(sweep.sessions, states, source, quant, CHUNK, device, {})
            ring.settle()
            lookahead = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            for layer in range(base.ref.N_LAYERS):
                keep = masks[layer] if masks else NATIVE
                if quant:
                    from stage1_kl_weights import PackedLayerWeights

                    bank = PackedLayerWeights(
                        source, quant, layer, NATIVE, True, device, decode, promoted=quant
                    )
                else:
                    bank = LayerWeights(source, None, layer, NATIVE, True, device, decode)
                control = (
                    iq2_bank(iq2_dir / f"layer-{layer:02d}.gguf", layer, sorted(overlays[layer]))
                    if iq2_dir and overlays[layer]
                    else None
                )
                blocks = {
                    v: Block(bank, v, timed=timing.span, source_ids=NATIVE if v == "full" else keep)
                    for v in variants
                }
                carries = dict.fromkeys(variants)
                finite = torch.ones((), device=device, dtype=torch.bool)
                batches = (
                    tile for group in sweep.groups for tile in base.tiles(group, CHUNK, capacity)
                )

                def queue(windows, *, layer=layer, lookahead=lookahead, pages=pages):
                    if windows and layer in base.ref.ENGRAM_LAYERS:
                        return lookahead.submit(
                            base.engram_tile, windows, layer, source, None, constants, pages
                        )
                    return None

                windows = next(batches)
                future = queue(windows)
                while windows:
                    encoded = future.result() if future else None
                    following = next(batches, None)
                    future = queue(following)
                    tiles = {}
                    for v, state in states.items():
                        carries[v], tiles[v] = base.layer_tile(
                            state,
                            blocks[v],
                            windows,
                            carries[v],
                            encoded,
                            SimpleNamespace(chunk=CHUNK),
                        )
                    if scan:
                        intrinsic(tiles["full"].routes, peak=peaks[layer])
                    if quant and turn is not None:
                        turn_rows = (
                            torch.from_numpy(
                                np.concatenate(
                                    [turn[w.session.path][w.lo : w.hi] != 0 for w in windows]
                                )
                            ).to(device)
                            if control
                            else None
                        )
                        intrinsic(
                            tiles["pruned"].routes,
                            native_overlay=overlays[layer],
                            protected=protected[layer],
                            damage=damage[layer],
                            iq2=control,
                            turn_rows=turn_rows,
                            sensitivity=sensitivity[layer],
                        )
                    base.moe_tile([t.routes for t in tiles.values()])
                    for v, tile in tiles.items():
                        post, mix = tile.control[1:]
                        residual = base.ref.hc_post(
                            tile.routes.out, tile.residual, post, mix
                        ).bfloat16()
                        for w, lo, hi in zip(windows, tile.cuts[:-1], tile.cuts[1:], strict=True):
                            finite &= (
                                residual[lo:hi].isfinite().all()
                                & tile.control[0][lo:hi].isfinite().all()
                            )
                            states[v].write("residual", w.offset, residual[lo:hi])
                            states[v].write("pre", w.offset, tile.control[0][lo:hi])
                    # The loop variable also owns a tile and, through its routes, the layer bank.
                    del tiles, tile, residual, post, mix, encoded
                    windows = following
                ring.settle()
                timing.settle()
                require(finite.item(), "nonfinite screen state")
                if bos_offsets is not None:
                    # BOS views into a device tensor would retain entire tiles until layer end.
                    for v in variants:
                        bos[v].append(spooled_bos(states[v], bos_offsets))
                del blocks, bank
                note_progress()
                print(f"screen layer {layer:02d}", flush=True)
            if quant and turn is not None:
                metrics = compare_head(states, sweep, source, quant, device, turn)
                head["head_delta"].extend(metrics["head_delta"])
                for dest, rows in zip(
                    head["matched_keep_nll"], metrics["matched_keep_nll"], strict=True
                ):
                    dest.extend(rows)
    return peaks, damage, head, bos, sensitivity


def load_turn_masks():
    spec = spec_from_file_location("tools.reference.deepseek_v4_1_flash.turn_control_1214", MASK)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def diverse_scan(args, source, constants, sessions, reserved, strata):
    ablation = json.loads(args.ablation.read_bytes())
    require(
        digest(args.outliers) == ablation["inputs"]["outlier-report.json"], "outlier input changed"
    )
    report = json.loads(args.outliers.read_bytes())
    fit_threshold = report["intrinsic_threshold"]
    require(np.isfinite(fit_threshold) and fit_threshold > 0, "invalid intrinsic threshold")
    fit = [
        sorted(
            {
                e["id"]
                for e in layer["experts"]
                if e["id"] < SOURCE_EXPERTS
                and (
                    e["taps"]["intrinsic"]["max_abs"] > fit_threshold
                    or e["id"] in layer["super_candidates"]["weighted"]
                )
            }
        )
        for layer in report["layers"]
    ]
    peaks, *_ = forward(source, sessions, ("full",), constants, scan=True)
    for view, groups in reserved.items():
        reserved[view] = sorted(set(groups) | set(ablation["reserved_families"][view]))
        _, _, all_groups = load_panel(view)
        require(len(set(all_groups) - set(reserved[view])) >= 2, "not enough release families")
    return {
        "reserved_families": reserved,
        "strata": strata,
        "ablation": ablation,
        "fit_extremes": fit,
        "diverse_extremes": [np.flatnonzero(layer > fit_threshold).tolist() for layer in peaks],
    }


def bos_gate(args, source, constants, keep, quant, ablation):
    from max_leak import write_seal

    # Each row is position zero of an independent causal sequence. Later tokens in the
    # confirmation entries cannot change these residuals, so replay just their BOS inputs.
    sessions, _, _ = load_panel("work")
    entries = ablation["bos_entry_indices"]
    panel = [replace(sessions[i], offset=j, length=1, base=True) for j, i in enumerate(entries)]
    require(
        ablation["bos_token_ids"]
        == [int(np.fromfile(s.path, dtype="<u4", count=1)[0]) for s in panel],
        "packed BOS panel differs from the ablation capture",
    )
    _, _, _, bos, _ = forward(source, panel, ("promoted",), constants, masks=keep, quant=quant)
    first = np.asarray(bos["promoted"])
    require(
        first.shape == (40, len(panel), base.ref.HC * base.ref.DIM), "incomplete packed BOS replay"
    )
    reference = np.asarray(ablation["bos_peaks_by_arm"], dtype=np.float64)[:, 0]
    receipt = check_bos(reference, np.abs(first).max(axis=(1, 2)))
    receipt["residual_rows_sha256"] = ablation["residual_rows_sha256"]
    receipt["report_only"] = args.bos_report_only
    write_seal(args.out.with_name("bos.json"), receipt)
    require(
        receipt["passed"] or receipt["report_only"],
        "packed BOS residual peak is outside 10% of full; see bos.json",
    )


def damage_gate(args, source, constants):
    from max_inputs import open_packed_snapshot
    from stage1_kl_weights import PackedWeights

    from tools.convert.deepseek_v4_1_flash.profiles import DECOMP

    screen = json.loads(args.confirmation.read_bytes())
    turn = load_turn_masks()
    sessions, bits = [], {}
    offset = 0
    for view in ("work", "decomp"):
        bound, scored, groups = load_panel(view)
        excluded = screen["reserved_families"][view]
        for s, (_, path, mask, *_unused) in zip(bound, turn.masks(view), strict=True):
            lo, hi = np.searchsorted(scored, (s.offset, s.offset + s.length))
            require(s.path == path and s.length == len(mask), "invalid turn holdout alignment")
            if lo < hi and int(groups[lo]) in excluded:
                continue
            if mask.any():
                length = int(np.flatnonzero(mask)[-1]) + 1
                sessions.append(replace(s, offset=offset, length=length))
                bits[path] = mask
                offset += length
    require(sessions, "no held-out turn-control rows")
    keep = read_keep(args.keep, max_experts=320)
    from tools.convert.deepseek_v4_1_flash.profiles import native_ids, read_native_keep

    overlay = read_native_keep(args.native_keep)
    with open_packed_snapshot(args.artifact, args.artifact_snapshot) as artifact:
        require(
            overlay == [native_ids(artifact, layer, DECOMP) for layer in range(len(keep))],
            "packed source precision differs from frozen protection",
        )
        quant = PackedWeights(artifact, source, keep, DECOMP)
        bos_gate(args, source, constants, keep, quant, screen["ablation"])
        # The BOS pass has settled its transfers and released its layer tensors.
        torch.cuda.empty_cache()
        _, damage, report, bos, sensitivity = forward(
            source,
            sessions,
            ("full", "pruned", "promoted"),
            constants,
            masks=keep,
            quant=quant,
            protected=list(map(set, overlay)),
            overlays=list(map(set, overlay)),
            turn=bits,
            iq2_dir=args.artifact.parent / "iq2-control",
        )
    severe = [
        [layer, e, *damage[layer, e].tolist()]
        for layer, row in enumerate(damage)
        for e, (peak, native, packed) in enumerate(row)
        if peak >= 100 and not 0.8 <= packed / native <= 1.25
    ]
    families = report["matched_keep_nll"]
    means = [float(np.mean(rows)) if rows else None for rows in families]
    sink_channels, changed = 0, []
    for i, (full, packed) in enumerate(zip(bos["full"], bos["promoted"], strict=True)):
        massive = np.abs(full) > 100
        sink_channels += int(massive.sum())
        same = np.abs(packed - full) <= 0.2 * np.abs(full)
        for session, channel in np.argwhere(massive & ~same):
            changed.append(
                [
                    i // 40,
                    i % 40,
                    int(session),
                    int(channel),
                    float(full[session, channel]),
                    float(packed[session, channel]),
                ]
            )
    local_iq2 = [
        [layer, e, int(n), float(np.sqrt(sse / ref)) if ref else None]
        for layer, row in enumerate(sensitivity)
        for e, (n, sse, ref) in enumerate(row)
        if n
    ]
    return {
        "outlier_damage": severe,
        "turn_rows": [len(r) for r in families],
        "head_token_ids": [1, 16, 30, 339, 1018, 10699, 128822, 128825],
        "head_same_input_max_abs_logit_delta": np.max(report["head_delta"], axis=0).tolist(),
        "output_norm_exact": 1,
        "iq2_vs_source_turn_expert_rmse": local_iq2,
        "turn_quant_nll_delta_nats": means,
        "sink_massive_values": sink_channels,
        "sink_outside_tolerance": changed,
        "passed": bool(any(families))
        and not severe
        and not changed
        and all(m is None or m <= 0.25 for m in means),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--outliers", type=Path)
    parser.add_argument("--ablation", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    for name in ("keep", "native-keep", "artifact", "confirmation"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--artifact-snapshot", type=json.loads)
    parser.add_argument("--bos-report-only", action="store_true")
    parser.add_argument("--precision-report-only", action="store_true")
    args = parser.parse_args()
    if (args.artifact is None) != (args.artifact_snapshot is None):
        parser.error("--artifact and --artifact-snapshot must be supplied together")
    if args.precision_report_only and not (args.artifact and args.bos_report_only):
        parser.error("--precision-report-only requires the beat-cal1 damage screen")
    if not args.artifact:
        sessions, reserved, strata = panel()
        if args.dry_run:
            print(json.dumps(strata))
            return
    with base.ReadFiles() as files:
        source = base.Source(SOURCE, files)
        base.check_source(source, range(base.ref.N_LAYERS))
        token_map, _ = build_compressed_token_map(SOURCE / "tokenizer.json")
        constants = derive_constants(np.asarray(token_map, dtype=np.int64))
        if args.artifact:
            payload = damage_gate(args, source, constants)
        else:
            payload = diverse_scan(args, source, constants, sessions, reserved, strata)
    if args.artifact:
        from max_leak import write_seal

        # The launcher binds the completed measurement before applying the release rule.
        write_seal(args.out, dict(payload, report_only=args.precision_report_only))
    else:
        with args.out.open("x") as stream:
            json.dump(payload, stream, allow_nan=False)


if __name__ == "__main__":
    sys.exit(main())
