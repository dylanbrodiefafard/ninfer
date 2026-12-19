"""Small audited native ablation and max-profile quantization-damage screens."""

import argparse
import json
import random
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
from stage1 import SOURCE, require
from stage1_kl import load_panel
from tools.reference.deepseek_v4_1_flash.measure_forward import Block, LayerWeights, gather_experts
from tools.reference.deepseek_v4_1_flash.measure_math import mm
from tools.reference.deepseek_v4_1_flash.measure_roles import role_file
from tools.reference.deepseek_v4_1_flash.measure_watchdog import note_progress
from tools.reference.deepseek_v4_1_flash.measure_weights import (
    SOURCE_EXPERTS,
    read_keep,
)
from torch.overrides import TorchFunctionMode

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


class FirstTokenMass(TorchFunctionMode):
    """Tap the real attention softmax; do not change any represented forward value."""

    def __init__(self, first_position, device):
        self.first_position = first_position
        self.rows = 0
        self.sums = torch.zeros(3, device=device, dtype=torch.float64)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if (
            func is torch.Tensor.softmax
            and result.ndim == 3
            and result.shape[1] == base.ref.N_HEADS
            and result.shape[2] >= base.ref.WINDOW + 1
        ):
            pos = torch.arange(
                self.first_position + self.rows,
                self.first_position + self.rows + len(result),
                device=result.device,
            )
            n = base.ref.WINDOW - 1 - pos
            valid = n >= 0
            # Slot zero of the causal input stream is not the learned zero-value sink.
            p = result[torch.arange(len(result), device=result.device), :, n.clamp_min(0)]
            self.sums += torch.stack(
                (
                    (p * valid[:, None]).sum(dtype=torch.float64),
                    (result[..., -1] * valid[:, None]).sum(dtype=torch.float64),
                    (valid.sum() * result.shape[1]).to(torch.float64),
                )
            )
            self.rows += len(result)
        return result


class TappedBlock(Block):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sink = torch.zeros(3, device=self.bank.device, dtype=torch.float64)

    def attention(self, x, pos, swa, *args):
        tap = FirstTokenMass(swa.position, x.device)
        with tap:
            result = super().attention(x, pos, swa, *args)
        require(tap.rows == len(x), "first-token attention tap did not cover the window")
        self.sink += tap.sums
        return result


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
    projections = [tensors[f"blk.{layer}.{part}"] for part in base.EXPERTS]
    if any(
        t.tensor_type != gguf.GGMLQuantizationType.IQ2_XS or len(t.data) != len(ids)
        for t in projections
    ):
        raise ValueError("IQ2 counterfactual does not cover the frozen native IDs")
    positions = {e: i for i, e in enumerate(ids)}

    def gather(expert, bank):
        slot = positions[expert]
        return tuple(
            bank.decode.gguf(
                torch.from_numpy(t.data[slot].copy()).to(bank.device),
                SimpleNamespace(ne=t.shape, type_name="IQ2_XS"),
            )
            .bfloat16()
            .transpose(1, 2)
            for t in projections
        )

    return gather


def repetition_onset(predictions):
    # This is a propensity in the teacher-forced argmax trace, not a generated roll-out.
    for i in range(len(predictions)):
        for period in range(1, 9):
            if i + 1 >= period * 3:
                a = i + 1 - 3 * period
                if (
                    predictions[a : a + period]
                    == predictions[a + period : a + 2 * period]
                    == (predictions[a + 2 * period : i + 1])
                ):
                    return a
    return None


def compare_head(states, sweep, source, quant, device, turn):
    norm = source.weight("norm.weight", device).float()
    head = source.weight("head.weight", device)
    qhead = quant.dense("output.weight", device, torch.bfloat16) if quant else None
    qnorm = quant.dense("output_norm.weight", device) if quant else None
    if quant:
        require(torch.equal(norm, qnorm), "packed output norm differs from the native checkpoint")
    boundaries = [1, 16, 30, 339, 1018, 10699, 128822, 128825]
    result = {
        v: {
            "nll_delta": [],
            "kl": [],
            "agreement": [],
            "role": [],
            "onset": [],
            "anchor_nll": [[] for _ in range(5)],
            "matched_keep_nll": [[] for _ in range(5)],
            "head_delta": [],
        }
        for v in states
        if v != "full"
    }
    for s in sweep.sessions:
        tokens = np.fromfile(s.path, dtype="<u4", count=s.length + 1)
        if turn is None:
            sidecar = role_file(s.path.parent.parent / "roles", s.path)
            roles = np.fromfile(sidecar, dtype=np.uint8, offset=1, count=s.length)
            require(len(roles) == s.length, "short audited roles")
            rows = np.unique(
                np.concatenate(
                    [
                        np.arange(min(s.length, 128)),
                        np.arange(max(0, s.length - 128), s.length),
                        *(np.flatnonzero(roles == role)[:128] for role in (1, 2, 3)),
                    ]
                )
            )
        else:
            rows = np.flatnonzero(turn[s.path][: s.length])
        predictions = {v: [] for v in states}
        for start in range(0, len(rows), 128):
            indices = rows[start : start + 128]
            target = torch.from_numpy(tokens[indices + 1].astype(np.int64)).to(device)
            laws = {}
            head_delta = None
            for variant, state in states.items():
                weight, n = (qhead, qnorm) if variant == "promoted" else (head, norm)
                # Read only adjacent runs of needed hidden states; long causal prefixes have
                # already been replayed and do not require vocabulary projection at every row.
                spans = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
                h = torch.cat(
                    [base.head_input(state, s.offset + int(r[0]), len(r), n) for r in spans]
                )
                logits = mm(h, weight.T).float()
                if quant and variant == "pruned":
                    head_delta = (mm(h, qhead[boundaries].T).float() - logits[:, boundaries]).abs()
                    head_delta = head_delta.amax(dim=0).cpu().tolist()
                logp = logits.log_softmax(dim=1)
                require(torch.isfinite(logp).all().item(), "nonfinite head score")
                laws[variant] = logp
                predictions[variant].extend(logp.argmax(dim=1).cpu().tolist())
            ref = laws["full"]
            for v, report in result.items():
                delta = ref - laws[v]
                nll = delta.gather(1, target[:, None]).squeeze(1).cpu().tolist()
                report["nll_delta"].extend(nll)
                report["kl"].extend((ref.exp() * delta).sum(dim=1).cpu().tolist())
                report["agreement"].extend(
                    (ref.argmax(dim=1) == laws[v].argmax(dim=1)).cpu().tolist()
                )
                if head_delta is not None:
                    report["head_delta"].append(head_delta)
                if turn is None:
                    report["role"].extend(roles[indices].tolist())
                else:
                    matched = (laws.get("pruned", ref) - laws[v]).gather(1, target[:, None])
                    matched = matched.squeeze(1).cpu().tolist()
                    for bit in range(5):
                        report["anchor_nll"][bit].extend(
                            value
                            for i, value in zip(indices, nll, strict=True)
                            if turn[s.path][i] & (1 << bit)
                        )
                        report["matched_keep_nll"][bit].extend(
                            value
                            for i, value in zip(indices, matched, strict=True)
                            if turn[s.path][i] & (1 << bit)
                        )
        if turn is None:
            for v, report in result.items():
                # Beginning and end are separate contiguous windows, even for long prefixes.
                for window in (
                    np.arange(min(s.length, 128)),
                    np.arange(max(128, s.length - 128), s.length),
                ):
                    where = np.searchsorted(rows, window)
                    report["onset"].append(
                        [repetition_onset([predictions[a][j] for j in where]) for a in ("full", v)]
                    )
    return result


def forward(
    source,
    sessions,
    variants,
    constants,
    *,
    masks=None,
    edits=None,
    quant=None,
    protected=None,
    overlays=None,
    turn=None,
    scan=False,
    iq2_dir=None,
):
    """One shared layer bank; each native/ablated/quantized stream has independent causal state."""
    device = base.gated_device()
    capacity = base.tile_capacity(SimpleNamespace(chunk=CHUNK, tile=TILE), len(variants))
    peaks = np.zeros((base.ref.N_LAYERS, SOURCE_EXPERTS))
    residuals = {v: [] for v in variants}
    bos = {v: [] for v in variants}
    sinks = {v: [] for v in variants}
    damage = np.zeros((*peaks.shape, 3))
    sensitivity = np.zeros_like(damage)
    head = {}
    sweeps = list(base.sweeps(sessions, len(variants), 32 * (1 << 30), capacity))
    for sweep in sweeps:
        require(not sweep.disk, "max screen requires RAM backing")
        with torch.inference_mode(), ExitStack() as stack:
            timing = base.Timing(device)
            pages = base.PageReads(stack, timing, 4 * (1 << 30), ())
            ring = base.SpoolRing(stack, device, timing)
            decode = base.ExpertDecode(device)
            states = {v: base.Spool(stack, None, v, ring, sweep.tokens) for v in variants}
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
                blocks = {}
                for v in variants:
                    selected = NATIVE if v == "full" else keep
                    if edits and layer in edits.get(v, {}):
                        selected = [e for e in keep if e not in edits[v][layer]]
                    blocks[v] = TappedBlock(bank, v, timed=timing.span, source_ids=selected)
                carries = dict.fromkeys(variants)
                finite = torch.ones((), device=device, dtype=torch.bool)
                layer_peaks = {
                    v: torch.zeros(base.ref.HC * base.ref.DIM, device=device) for v in variants
                }
                layer_bos = {v: [] for v in variants}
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
                    if quant:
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
                        _, post, mix = tile.control
                        residual = base.ref.hc_post(
                            tile.routes.out, tile.residual, post, mix
                        ).bfloat16()
                        layer_peaks[v] = torch.maximum(
                            layer_peaks[v], residual.flatten(1).abs().amax(0)
                        )
                        for w, lo, hi in zip(windows, tile.cuts[:-1], tile.cuts[1:], strict=True):
                            if w.lo == 0:
                                layer_bos[v].append(residual[lo].flatten())
                            finite &= (
                                residual[lo:hi].isfinite().all()
                                & tile.control[0][lo:hi].isfinite().all()
                            )
                            states[v].write("residual", w.offset, residual[lo:hi])
                            states[v].write("pre", w.offset, tile.control[0][lo:hi])
                    del tiles, encoded
                    windows = following
                ring.settle()
                timing.settle()
                require(finite.item(), "nonfinite screen state")
                for v, block in blocks.items():
                    residuals[v].append(layer_peaks[v].cpu().tolist())
                    sinks[v].append(block.sink.cpu().tolist())
                    bos[v].append(torch.stack(layer_bos[v]).float().cpu().numpy())
                del block, blocks, bank
                note_progress()
                print(f"screen layer {layer:02d}", flush=True)
            metrics = compare_head(states, sweep, source, quant, device, turn)
            for v, values in metrics.items():
                target = head.setdefault(v, {name: [] for name in values})
                for name, rows in values.items():
                    if name in ("anchor_nll", "matched_keep_nll") and len(target[name]):
                        for merged, part in zip(target[name], rows, strict=True):
                            merged.extend(part)
                    else:
                        target[name].extend(rows)
    return peaks, residuals, sinks, damage, head, bos, sensitivity


def load_turn_masks():
    spec = spec_from_file_location("tools.reference.deepseek_v4_1_flash.turn_control_1214", MASK)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def by_role(report):
    roles = np.asarray(report["role"])
    return {
        int(role): {
            "rows": int(np.count_nonzero(roles == role)),
            **{
                name: float(np.mean(np.asarray(report[name])[roles == role]))
                for name in ("nll_delta", "kl", "agreement")
            },
        }
        for role in np.unique(roles)
    }


def confirmation(args, source, constants, sessions, reserved, strata):
    raw = json.loads(args.outliers.read_bytes())
    fit_threshold = raw["intrinsic_threshold"]
    fit = [
        {
            e["id"]
            for e in layer["experts"]
            if e["id"] < SOURCE_EXPERTS
            and (
                e["taps"]["intrinsic"]["max_abs"] > fit_threshold
                or e["id"] in layer["super_candidates"]["weighted"]
            )
        }
        for layer in raw["layers"]
    ]
    peaks, residual, _, _, _, _, _ = forward(source, sessions, ("full",), constants, scan=True)
    require(len(residual["full"]) == base.ref.N_LAYERS, "confirmation panel exceeds one RAM sweep")
    diverse = [set(np.flatnonzero(layer > fit_threshold).tolist()) for layer in peaks]
    candidates = [(layer, e) for layer, ids in enumerate(fit) for e in sorted(ids | diverse[layer])]
    summary = []
    rng = random.Random(1214)
    for layer, expert in candidates:
        control = rng.choice(sorted(set(NATIVE) - fit[layer] - diverse[layer]))
        edits = {"minus": {layer: {expert}}, "random": {layer: {control}}}
        _, res, mass, _, reports, bos, _ = forward(
            source, sessions, ("full", *edits), constants, edits=edits
        )
        v = "minus"
        head = reports[v]
        before = np.abs(np.asarray(bos["full"])[layer:])
        after = np.abs(np.asarray(bos[v])[layer:])
        random_after = np.abs(np.asarray(bos["random"])[layer:])
        affected = (before > 100) & (after < 0.8 * before) & (random_after >= 0.8 * before)
        random_kl = float(np.mean(reports["random"]["kl"]))
        kl = float(np.mean(head["kl"]))
        a = np.asarray(mass["full"])[layer:].sum(axis=0)
        b = np.asarray(mass[v])[layer:].sum(axis=0)
        summary.append(
            {
                "layer": layer,
                "expert": expert,
                "random_expert": control,
                "loss_delta": float(np.mean(head["nll_delta"])),
                "random_loss_delta": float(np.mean(reports["random"]["nll_delta"])),
                "kl": kl,
                "random_kl": random_kl,
                "top1_agreement": float(np.mean(head["agreement"])),
                "random_agreement": float(np.mean(reports["random"]["agreement"])),
                "by_role": by_role(head),
                "random_by_role": by_role(reports["random"]),
                "attenuated_massive_channels": int(affected.sum()),
                "bos_peaks": [float(before.max()), float(after.max()), float(random_after.max())],
                "residual_peaks": [float(np.max(res[a])) for a in ("full", "minus", "random")],
                "first_token_mass": [float(a[0] / a[2]), float(b[0] / b[2])],
                "learned_sink_mass": [float(a[1] / a[2]), float(b[1] / b[2])],
                "argmax_repeat_onsets": head["onset"],
                "random_repeat_onsets": reports["random"]["onset"],
                "confirmed": bool(affected.any() and kl >= max(1e-3, 10 * random_kl)),
                "diverse_intrinsic_peak": peaks[layer, expert],
            }
        )
    protected = [set(ids) for ids in diverse]
    for row in summary:
        if row["confirmed"]:
            protected[row["layer"]].add(row["expert"])
    return {
        "reserved_families": reserved,
        "strata": strata,
        "ablation": summary,
        "must_keep": [sorted(ids) for ids in protected],
    }


def damage_gate(args, source, constants):
    from stage1_kl_weights import PackedWeights

    from tools.artifact.container import Artifact
    from tools.convert.deepseek_v4_1_flash.profiles import DECOMP

    turn = load_turn_masks()
    sessions, bits = [], {}
    offset = 0
    for view in ("work", "decomp"):
        bound, scored, groups = load_panel(view)
        excluded = json.loads(args.confirmation.read_bytes())["reserved_families"][view]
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
    with Artifact.open(args.artifact) as artifact:
        require(
            overlay == [native_ids(artifact, layer, DECOMP) for layer in range(len(keep))],
            "packed source precision differs from frozen protection",
        )
        quant = PackedWeights(artifact, source, keep, DECOMP)
        _, _, _, damage, report, bos, sensitivity = forward(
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
    families = report["promoted"]["matched_keep_nll"]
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
        "head_same_input_max_abs_logit_delta": np.max(
            report["promoted"]["head_delta"], axis=0
        ).tolist(),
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
    parser.add_argument("--dry-run", action="store_true")
    for name in ("keep", "native-keep", "artifact", "confirmation"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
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
            payload = confirmation(args, source, constants, sessions, reserved, strata)
    with args.out.open("x") as stream:
        json.dump(payload, stream, allow_nan=False)
    require(payload.get("passed", True), "protected precision gate failed; see numeric report")


if __name__ == "__main__":
    sys.exit(main())
