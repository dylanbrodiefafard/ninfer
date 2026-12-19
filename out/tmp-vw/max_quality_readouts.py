"""Report-only full-vocabulary and residual reductions on the paired 1214 KL sweeps."""

from contextlib import contextmanager, suppress
from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
from types import SimpleNamespace

import numpy as np
import torch
from max_leak import write_seal
from stage1 import V4

TEMPERATURES = (0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10)
ARMS = dict(full="full", quantized="cal1", promoted="candidate")
# Dedicated 1214 template tokens. A role sidecar must also identify a delimiter as framing.
DELIMITERS = dict(
    system=128799,
    user=128803,
    assistant=128804,
    reminder=128828,
    eot=1,
    think_open=128821,
    think_close=128822,
)
CHANNELS = (2455, 529)


def turn_control_labels(view, sessions):
    """Reuse the audited, ownership-clipped next-target labels used by the collector."""
    from max_audit_1214 import MASK

    spec = spec_from_file_location("tools.reference.deepseek_v4_1_flash.turn_control_1214", MASK)
    mask = module_from_spec(spec)
    spec.loader.exec_module(mask)
    remaining = {s.path: s for s in sessions}
    labels = {}
    for row, path, bits, preceding, _, transitions in mask.masks(view):
        if (session := remaining.pop(path, None)) is None:
            continue
        if row["length"] != session.length or len(bits) != session.length:
            raise ValueError("turn-control mask differs from replay coordinates")
        eot = (bits & 1) != 0
        labels[path] = dict(
            turn_control=bits != 0,
            **{name: (bits & (1 << i)) != 0 for i, name in enumerate(mask.FAMILIES)},
            eot_after_visible=eot & (preceding == mask.Role.ASSISTANT_TEXT),
            eot_after_tool=eot & (preceding == mask.Role.ASSISTANT_TOOL_CALL),
            final_answer_start=(transitions & mask.FINAL_ANSWER) != 0,
            after_close_tool=(transitions & mask.AFTER_CLOSE_TOOL) != 0,
            after_close_eot=(transitions & mask.AFTER_CLOSE_EOT) != 0,
        )
    if remaining:
        raise ValueError("incomplete turn-control replay labels")
    return labels


def first_delimiters(ids, roles):
    """First input position of each template delimiter kind, excluding BOS and literal text."""
    return {
        name: int(rows[0]) + 1
        for name, token in DELIMITERS.items()
        if len(rows := np.flatnonzero((ids[1:] == token) & (roles[1:] == 0)))
    }


def temperature_columns(full, arm):
    """Each law contains full-vocabulary FP32 log probabilities at unit temperature."""
    logp, p, _, _ = full
    logq, _, entropy, _ = arm
    cols = []
    for tau in TEMPERATURES:
        if tau == 1.0:
            scaled, h = logq, entropy
        else:
            # Dividing log-softmax values rather than logits only changes the row offset.
            scaled = (logq / tau).log_softmax(dim=-1)
            h = -(scaled.exp() * scaled).sum(dim=-1)
        cols.append(torch.stack(((p * (logp - scaled)).sum(dim=-1), h), dim=-1))
    return torch.stack(cols, dim=1)


class TemperatureGrid:
    def __init__(self, sessions, scored, labels):
        anchors = np.concatenate(
            [s.offset + np.flatnonzero(labels[s.path]["turn_control"]) for s in sessions]
        )
        self.extra = np.setdiff1d(anchors, scored, assume_unique=True)
        self.indices = np.union1d(scored, anchors)
        self.scored = np.isin(self.indices, scored, assume_unique=True)
        self.classes = {
            name: np.zeros(len(self.indices), dtype=bool) for name in next(iter(labels.values()))
        }
        for s in sessions:
            lo, hi = np.searchsorted(self.indices, (s.offset, s.offset + s.length))
            local = self.indices[lo:hi] - s.offset
            for name, mask in labels[s.path].items():
                self.classes[name][lo:hi] = mask[local]
        n = len(self.indices)
        self.full_entropy = np.full(n, np.nan, np.float32)
        self.values = np.full((2, n, len(TEMPERATURES), 2), np.nan, np.float32)
        self.flips = np.zeros(n, dtype=bool)

    def tile(self, indices, full, cal1, candidate):
        _, _, entropy, top = full
        rows = np.searchsorted(self.indices, indices)
        arms = (cal1, candidate)
        reduced = (
            torch.cat(
                (
                    entropy[:, None],
                    *(temperature_columns(full, law).flatten(1) for law in arms),
                    ((top != cal1[3]) | (top != candidate[3]))[:, None],
                ),
                dim=1,
            )
            .cpu()
            .numpy()
        )
        self.full_entropy[rows] = reduced[:, 0]
        self.values[:, rows] = reduced[:, 1:-1].reshape(-1, 2, len(TEMPERATURES), 2).swapaxes(0, 1)
        self.flips[rows] = reduced[:, -1] != 0

    def report(self):
        if not (np.isfinite(self.values).all() and np.isfinite(self.full_entropy).all()):
            raise ValueError("incomplete temperature readout")
        result = {}
        for i, arm in enumerate(("cal1", "candidate")):
            splits = result[arm] = {}
            for name, mask in dict(
                all_assistant=self.scored,
                **self.classes,
                top1_flip=self.scored & self.flips,
            ).items():
                n = int(mask.sum())
                if not n:
                    splits[name] = dict(rows=0, kl_nats=None, entropy_ratio=None)
                    continue
                kl, h = self.values[i, mask].mean(axis=0, dtype=np.float64).T
                h_full = float(self.full_entropy[mask].mean(dtype=np.float64))
                splits[name] = dict(
                    rows=n,
                    kl_nats=kl.tolist(),
                    entropy_ratio=(h / h_full).tolist() if h_full > 0 else None,
                )
        return dict(temperatures=TEMPERATURES, supplemental_head_rows=len(self.extra), arms=result)


class ResidualPeaks:
    def __init__(self, sessions, tokens, roles, layers, lanes):
        self.positions = {}
        self.counts = dict(bos=len(sessions), non_bos=sum(s.length - 1 for s in sessions))
        self.counts.update(dict.fromkeys(DELIMITERS, 0))
        self.layers = layers
        self.peaks = {}
        self.tails = {}
        self.non_bos_samples = self.counts["non_bos"] * lanes
        # Linear p99.9 is (N - 1) / 1000 ranks down from the maximum. Only
        # the tail through the lower interpolation endpoint can affect the result.
        self.tail_rank, self.tail_remainder = divmod(self.non_bos_samples - 1, 1000)
        self.tail_size = self.tail_rank + 1 + bool(self.tail_remainder)
        for session in sessions:
            ids = tokens[session.path][: session.length]
            positions = first_delimiters(ids, roles[session.path][: session.length])
            for name in positions:
                self.counts[name] += 1
            self.positions[session.path] = positions

    def record(self, layer, variant, window, residual):
        def accumulate(name, value):
            key = (variant, layer, name)
            old = self.peaks.get(key)
            self.peaks[key] = value if old is None else torch.maximum(old, value)

        if window.lo == 0:
            accumulate("bos", residual[0].abs().amax())
        start = int(window.lo == 0)
        if len(residual) > start:
            non_bos = residual[start:]
            values = torch.stack([non_bos[:, :, c] for c in CHANNELS], dim=-1)
            values = values.flatten(0, 1).abs()
            key = (variant, layer)
            seen, tail = self.tails.get(key, (0, None))
            seen += len(values)
            if tail is not None:
                values = torch.cat((tail, values))
            self.tails[key] = (
                seen,
                values.topk(min(self.tail_size, len(values)), dim=0, sorted=False).values,
            )
        for name, row in self.positions[window.session.path].items():
            if window.lo <= row < window.hi:
                lanes = residual[row - window.lo].abs()
                accumulate(
                    name, torch.stack((lanes.amax(), *(lanes[:, c].amax() for c in CHANNELS)))
                )

    def report(self):
        return dict(
            rows=self.counts,
            delimiter_columns=("all_channels", *(f"channel_{c}" for c in CHANNELS)),
            non_bos_columns=tuple(f"channel_{c}" for c in CHANNELS),
            non_bos_samples=self.non_bos_samples,
            arms={
                arm: {
                    "bos": self.by_layer(variant, "bos"),
                    "non_bos": self.non_bos_by_layer(variant),
                    "first_delimiter": {name: self.by_layer(variant, name) for name in DELIMITERS},
                }
                for variant, arm in ARMS.items()
            },
        )

    def non_bos_by_layer(self, variant):
        if not self.non_bos_samples:
            return dict(p99_9=None, max=None)
        rows = []
        for layer in range(self.layers):
            seen, tail = self.tails[variant, layer]
            if seen != self.non_bos_samples:
                raise ValueError("incomplete non-BOS residual readout")
            ordered = tail.sort(dim=0, descending=True).values
            rows.append(torch.stack((ordered[0], ordered[self.tail_rank], ordered[-1])))
        maximum, upper, lower = torch.stack(rows, dim=1).float().cpu().numpy()
        frac = self.tail_remainder / 1000
        p99_9 = upper.astype(np.float64) * (1 - frac) + lower.astype(np.float64) * frac
        return dict(p99_9=p99_9.tolist(), max=maximum.tolist())

    def by_layer(self, variant, name):
        if not self.counts[name]:
            return None
        return (
            torch.stack([self.peaks[variant, layer, name] for layer in range(self.layers)])
            .cpu()
            .tolist()
        )


@contextmanager
def observe(ref, work, view, sessions, indices):
    """Observe the max worker's existing sweeps without changing its release head."""
    grid = peaks = None
    # Diagnostic errors must neither block the paired gates nor expose evidence.
    with suppress(Exception):
        grid = TemperatureGrid(sessions, indices, turn_control_labels(view, sessions))
    with suppress(Exception):
        from tools.reference.deepseek_v4_1_flash.measure_roles import role_file

        tokens, roles = {}, {}
        for session in sessions:
            path, count = session.path, session.length + 1
            tokens[path] = np.fromfile(path, dtype="<u4", count=count)
            roles[path] = np.fromfile(
                role_file(V4 / "evaluation/roles", path), np.uint8, count=count
            )
            if not len(tokens[path]) == len(roles[path]) == count:
                raise ValueError("incomplete diagnostic row evidence")
        peaks = ResidualPeaks(sessions, tokens, roles, ref.ref.N_LAYERS, ref.ref.HC)

    publish = ref.publish_tile
    head = ref.output_head
    distribution = ref.distribution

    def publish_tile(state, windows, tile, finite):
        if peaks is None:
            return publish(state, windows, tile, finite)
        # The spool write sees the represented BF16 values after the reference post-MoE cast.
        write = state.write
        spans = iter(windows)
        block = tile.routes.block

        def write_observed(name, row, value):
            nonlocal peaks
            if name == "residual" and peaks is not None:
                try:
                    peaks.record(block.L, block.variant, next(spans), value)
                except Exception:
                    peaks = None
            return write(name, row, value)

        state.write = write_observed
        try:
            return publish(state, windows, tile, finite)
        finally:
            del state.write

    @contextmanager
    def observe_laws(rows):
        nonlocal grid
        cursor = 0
        laws = []

        def observe_distribution(logits):
            nonlocal cursor, grid
            law = distribution(logits)
            if grid is not None:
                laws.append(law)
                if len(laws) == len(ARMS):
                    try:
                        end = cursor + len(logits)
                        grid.tile(rows[cursor:end], *laws)
                        cursor = end
                    except Exception:
                        grid = None
                    finally:
                        laws.clear()
            return law

        ref.distribution = observe_distribution
        try:
            yield
            if cursor != len(rows) or laws:
                grid = None
        finally:
            ref.distribution = distribution

    def output_head(
        states, sweep, source, quant, args, device, pairs, metrics, stats, *, score_rows
    ):
        nonlocal grid
        if grid is None or tuple(states) != tuple(ARMS):
            return head(
                states,
                sweep,
                source,
                quant,
                args,
                device,
                pairs,
                metrics,
                stats,
                score_rows=score_rows,
            )

        def in_sweep(rows):
            lo, hi = np.searchsorted(rows, (sweep.offset, sweep.offset + sweep.tokens))
            return rows[lo:hi]

        extra = in_sweep(grid.extra)
        head_source, head_quant = source, quant
        if len(extra):
            # Both head evaluations use the same resident weights. Keep the release mask and
            # GEMM shapes exact; project only missed anchors from the still-live final spools.
            head_source = SimpleNamespace(weight=cache(source.weight))
            head_quant = SimpleNamespace(dense=cache(quant.dense))
        with observe_laws(in_sweep(score_rows)):
            result = head(
                states,
                sweep,
                head_source,
                head_quant,
                args,
                device,
                pairs,
                metrics,
                stats,
                score_rows=score_rows,
            )
        if grid is not None and len(extra):
            try:
                with observe_laws(extra):
                    head(
                        states,
                        sweep,
                        head_source,
                        head_quant,
                        args,
                        device,
                        (),
                        np.empty((len(extra), len(states)), dtype=np.float32),
                        stats,
                        score_rows=extra,
                    )
            except Exception:
                grid = None
        return result

    ref.publish_tile, ref.output_head = publish_tile, output_head
    try:
        yield
    finally:
        ref.publish_tile, ref.output_head = publish, head
        for name, report in (("temperature-grid", grid), ("residual-peaks", peaks)):
            try:
                if report is not None:
                    write_seal(work / f"{name}-{view}.json", report.report())
                    continue
            except Exception:
                pass
            with suppress(OSError):
                print(f"{view}: diagnostic {name} unavailable", flush=True)
