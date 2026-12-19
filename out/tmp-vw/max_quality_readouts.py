"""Report-only full-vocabulary and residual reductions on the paired 1214 KL sweeps."""

from contextlib import contextmanager, suppress

import numpy as np
import torch
from max_leak import write_seal
from stage1 import V4

TEMPERATURES = (0.6, 0.7, 0.8, 0.9, 1.0, 1.1)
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
# The token sequence of the 1214 DSML block opener, as in the audited turn-control mask.
TOOL_START = (30, 128825, 10699, 1018)
CHANNELS = (2455, 529)


def row_classes(ids, roles, rows):
    """Classify scored next targets, not the input tokens at their logit positions."""
    from tools.reference.deepseek_v4_1_flash.measure_roles import Role

    starts = np.flatnonzero((ids == TOOL_START[0]) & (roles == Role.ASSISTANT_TOOL_CALL))
    starts = starts[(starts > 0) & (starts <= len(ids) - len(TOOL_START))]
    for offset, token in enumerate(TOOL_START[1:], 1):
        starts = starts[ids[starts + offset] == token]
    targets = rows + 1
    return np.column_stack((ids[targets] == 1, ids[targets] == 128822, np.isin(targets, starts)))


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
    def __init__(self, sessions, indices, tokens, roles):
        self.classes = np.empty((len(indices), 3), dtype=bool)
        for session in sessions:
            lo, hi = np.searchsorted(indices, (session.offset, session.offset + session.length))
            self.classes[lo:hi] = row_classes(
                tokens[session.path], roles[session.path], indices[lo:hi] - session.offset
            )
        self.full_entropy = np.full(len(indices), np.nan, np.float32)
        self.values = np.full((2, len(indices), len(TEMPERATURES), 2), np.nan, np.float32)
        self.flips = np.zeros((2, len(indices)), dtype=bool)

    def tile(self, start, full, cal1, candidate):
        _, _, entropy, top = full
        rows = slice(start, start + len(entropy))
        arms = (cal1, candidate)
        reduced = (
            torch.cat(
                (
                    entropy[:, None],
                    *(temperature_columns(full, law).flatten(1) for law in arms),
                    *((top != law[3])[:, None] for law in arms),
                ),
                dim=1,
            )
            .cpu()
            .numpy()
        )
        self.full_entropy[rows] = reduced[:, 0]
        self.values[:, rows] = reduced[:, 1:-2].reshape(-1, 2, len(TEMPERATURES), 2).swapaxes(0, 1)
        self.flips[:, rows] = reduced[:, -2:].T != 0

    def report(self):
        if not (np.isfinite(self.values).all() and np.isfinite(self.full_entropy).all()):
            raise ValueError("incomplete temperature readout")
        classes = dict(zip(("eot", "think_close", "tool_start"), self.classes.T, strict=True))
        result = {}
        for i, arm in enumerate(("cal1", "candidate")):
            splits = result[arm] = {}
            for name, mask in dict(
                all_assistant=np.ones(len(self.full_entropy), dtype=bool),
                **classes,
                top1_flip=self.flips[i],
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
        return dict(temperatures=TEMPERATURES, arms=result)


class ResidualPeaks:
    def __init__(self, sessions, tokens, roles, layers):
        self.positions = {}
        self.counts = dict(bos=len(sessions), non_bos=sum(s.length - 1 for s in sessions))
        self.counts.update(dict.fromkeys(DELIMITERS, 0))
        self.layers = layers
        self.peaks = {}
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
            accumulate("non_bos", residual[start:, :, 529].abs().amax())
        for name, row in self.positions[window.session.path].items():
            if window.lo <= row < window.hi:
                lanes = residual[row - window.lo].abs()
                accumulate(
                    name, torch.stack((lanes.amax(), *(lanes[:, c].amax() for c in CHANNELS)))
                )

    def report(self):
        return dict(
            rows=self.counts,
            delimiter_columns=("all_channels", "channel_2455", "channel_529"),
            arms={
                arm: {
                    "bos": self.by_layer(variant, "bos"),
                    "non_bos_channel_529": self.by_layer(variant, "non_bos"),
                    "first_delimiter": {name: self.by_layer(variant, name) for name in DELIMITERS},
                }
                for variant, arm in ARMS.items()
            },
        )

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
    """Attach only to the max worker; do not change reference rows, arithmetic or spools."""
    grid = peaks = None
    try:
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
        grid = TemperatureGrid(sessions, indices, tokens, roles)
        peaks = ResidualPeaks(sessions, tokens, roles, ref.ref.N_LAYERS)
    except Exception:
        # Diagnostics must not block the paired gates, and errors must not expose evidence.
        pass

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

    def output_head(states, sweep, *args, **kwargs):
        nonlocal grid
        # The head visits selected rows in increasing spool order and emits one law per arm.
        start = int(np.searchsorted(indices, sweep.offset))
        end = int(np.searchsorted(indices, sweep.offset + sweep.tokens))
        laws = []

        def observe_distribution(logits):
            nonlocal start, grid
            law = distribution(logits)
            if grid is not None:
                laws.append(law)
                if len(laws) == len(ARMS):
                    try:
                        grid.tile(start, *laws)
                        start += len(logits)
                    except Exception:
                        grid = None
                    finally:
                        laws.clear()
            return law

        if grid is None or tuple(states) != tuple(ARMS):
            return head(states, sweep, *args, **kwargs)
        ref.distribution = observe_distribution
        try:
            result = head(states, sweep, *args, **kwargs)
            if start != end or laws:
                grid = None
            return result
        finally:
            ref.distribution = distribution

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
