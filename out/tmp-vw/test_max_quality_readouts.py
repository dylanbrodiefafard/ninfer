import json
from types import SimpleNamespace

import max_quality_readouts as diag
import numpy as np
import pytest
import torch


def distribution(logits):
    logp = logits.log_softmax(dim=-1)
    p = logp.exp()
    return logp, p, -(p * logp).sum(dim=-1), logits.argmax(dim=-1)


def test_temperature_grid_against_independent_full_vocab_formula(tmp_path):
    path = tmp_path / "prompt.u32"
    session = SimpleNamespace(path=path, offset=0, length=7)
    labels = {
        name: np.isin(np.arange(session.length), rows)
        for name, rows in dict(
            turn_control=[0, 1, 2], eot=[0], think_close=[1], tool_start=[2]
        ).items()
    }
    grid = diag.TemperatureGrid([session], np.array([2, 6]), {path: labels})
    np.testing.assert_array_equal(grid.extra, [0, 1])
    logits = np.array(
        [
            [[2, 1, -1], [1, -1, 0], [1, 0, -1], [5, 1, 0]],
            [[1, 2, -1], [1, -1, 0], [1, -1, -1], [1, 3, 0]],
            [[2, 1, -1], [0, -1, 1], [1, 0, -1], [4, 1, 0]],
        ],
        dtype=np.float64,
    )
    grid.tile(grid.indices, *(distribution(torch.tensor(x, dtype=torch.float32)) for x in logits))
    report = grid.report()
    assert report["temperatures"] == (0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10)

    def softmax(x):
        weight = np.exp(x)
        return weight / weight.sum(axis=-1, keepdims=True)

    p = softmax(logits[0])
    for i, arm in enumerate(("cal1", "candidate"), start=1):
        splits = report["arms"][arm]
        # Both arms report on the cal1-only scored flip, but not on supplemental flips.
        for group, rows in dict(
            all_assistant=[2, 3],
            turn_control=[0, 1, 2],
            eot=[0],
            think_close=[1],
            tool_start=[2],
            top1_flip=[3],
        ).items():
            expected = []
            for tau in report["temperatures"]:
                a, b = p[rows], softmax(logits[i, rows] / tau)
                expected.append(
                    (
                        (a * np.log(a / b)).sum(axis=-1).mean(),
                        (b * np.log(b)).sum() / (a * np.log(a)).sum(),
                    )
                )
            assert splits[group]["rows"] == len(rows)
            np.testing.assert_allclose(
                np.array([splits[group]["kl_nats"], splits[group]["entropy_ratio"]]).T,
                expected,
                rtol=5e-7,
                atol=2e-7,
            )


def test_non_bos_tail_matches_pooled_bf16_values():
    sessions = [SimpleNamespace(path=i, length=n) for i, n in enumerate((98, 409))]
    tokens = {s.path: np.zeros(s.length, dtype=np.uint32) for s in sessions}
    roles = {s.path: np.zeros(s.length, dtype=np.uint8) for s in sessions}
    peaks = diag.ResidualPeaks(sessions, tokens, roles, layers=2, lanes=4)
    rng = np.random.default_rng(1)
    expected = {}
    for arm_idx, (variant, arm) in enumerate(diag.ARMS.items(), start=1):
        expected[arm] = []
        for layer in range(2):
            samples = []
            for s in sessions:
                residual = torch.zeros(s.length, 4, 5120, dtype=torch.bfloat16)
                channels = rng.normal(size=(s.length, 4, 2)) * [arm_idx, layer + 1]
                channels[0] = 100
                represented = torch.tensor(channels, dtype=torch.bfloat16)
                residual[:, :, list(diag.CHANNELS)] = represented
                samples.append(represented[1:].double().numpy().reshape(-1, 2))
                for lo, hi in ((0, 1), (1, 57), (57, s.length)):
                    peaks.record(
                        layer, variant, SimpleNamespace(lo=lo, hi=hi, session=s), residual[lo:hi]
                    )
            pooled = np.abs(np.concatenate(samples))
            expected[arm].append((np.quantile(pooled, 0.999, axis=0), pooled.max(axis=0)))
    report = peaks.report()
    assert report["rows"]["non_bos"] == 505
    assert report["non_bos_samples"] == 2020
    assert report["non_bos_columns"] == ("channel_2455", "channel_529")
    for arm, layers in expected.items():
        p99_9, maximum = zip(*layers, strict=True)
        np.testing.assert_allclose(
            report["arms"][arm]["non_bos"]["p99_9"], p99_9, rtol=0, atol=1e-12
        )
        np.testing.assert_array_equal(report["arms"][arm]["non_bos"]["max"], maximum)


@pytest.mark.parametrize("failure", [None, "write", "extra"])
def test_observer_adds_only_missing_head_rows_without_changing_gate(tmp_path, monkeypatch, failure):
    role_dir = tmp_path / "evaluation/roles"
    role_dir.mkdir(parents=True)
    monkeypatch.setattr(diag, "V4", tmp_path)
    if failure == "write":

        def fail(*_):
            raise OSError("diagnostic disk error")

        monkeypatch.setattr(diag, "write_seal", fail)
    path = tmp_path / "prompt.u32"
    np.array([0, diag.DELIMITERS["user"], diag.DELIMITERS["user"], 3], dtype="<u4").tofile(path)
    np.array([0, 1, 0, 1], dtype=np.uint8).tofile(role_dir / "prompt.u8")
    session = SimpleNamespace(path=path, offset=3, length=3)
    indices = np.array([3, 5])
    mask = np.array([False, True, False])
    monkeypatch.setattr(
        diag, "turn_control_labels", lambda *_: {path: dict(turn_control=mask, eot=mask)}
    )
    ref = SimpleNamespace(distribution=distribution, ref=SimpleNamespace(N_LAYERS=1, HC=4))
    projected = []
    weight_loads = []
    written = []

    class Spool:
        def write(self, name, row, value):
            written.append((name, row, value))

    def weight(name):
        weight_loads.append(name)
        return torch.eye(2)

    def head(states, sweep, source, quant, _args, _device, pairs, metrics, _stats, *, score_rows):
        dense, packed = source.weight("full"), quant.dense("packed")
        projected.append((score_rows.tolist(), pairs))
        if failure == "extra" and not pairs:
            raise RuntimeError("supplemental head failed")
        laws = [
            ref.distribution(state[score_rows - sweep.offset] @ (dense if i == 0 else packed))
            for i, state in enumerate(states.values())
        ]
        if pairs:
            logp, p, _, _ = laws[0]
            metrics[:] = torch.stack(
                [(p * (logp - law[0])).sum(-1) for law in laws[1:]], dim=1
            ).numpy()
        return laws

    def publish(state, windows, tile, _finite):
        for win in windows:
            state.write("residual", win.lo, tile.residual[win.lo : win.hi])
            state.write("pre", win.lo, tile.residual[win.lo : win.hi, 0, 0])

    ref.output_head, ref.publish_tile = head, publish
    sweep = SimpleNamespace(offset=3, tokens=session.length)
    states = {
        v: torch.tensor([[4.0, 1.0], [1.0, i + 2.0], [2.0, i + 1.0]])
        for i, v in enumerate(diag.ARMS)
    }
    windows = [SimpleNamespace(lo=lo, hi=hi, session=session) for lo, hi in ((0, 2), (2, 3))]
    source, quant = SimpleNamespace(weight=weight), SimpleNamespace(dense=weight)
    pairs = (("full", "quantized"), ("full", "promoted"))
    expected = np.empty((2, 2), np.float32)
    gate = np.empty_like(expected)
    baseline = head(
        states, sweep, source, quant, None, None, pairs, expected, None, score_rows=indices
    )
    projected.clear()
    weight_loads.clear()
    with diag.observe(ref, tmp_path, "work", [session], indices):
        for i, variant in enumerate(states, start=1):
            residual = torch.zeros(3, 4, 5120, dtype=torch.bfloat16)
            residual[0, 0, 529] = 100 * i  # BOS must not enter the non-BOS peak.
            residual[1, 2, 529] = -9 * i  # A literal role token, not a framing delimiter.
            residual[2, 3, 529] = -5 * i
            residual[2, 1, 2455] = -7 * i
            block = SimpleNamespace(L=0, variant=variant)
            tile = SimpleNamespace(residual=residual, routes=SimpleNamespace(block=block))
            ref.publish_tile(Spool(), windows, tile, None)
        observed = ref.output_head(
            states, sweep, source, quant, None, None, pairs, gate, None, score_rows=indices
        )
    assert projected == [([3, 5], pairs), ([4], ())]
    assert weight_loads == ["full", "packed"]
    assert len(written) == len(states) * len(windows) * 2
    assert torch.equal(written[-2][2], residual[2:])
    np.testing.assert_array_equal(gate, expected)
    for law, original in zip(observed, baseline, strict=True):
        assert all(torch.equal(a, b) for a, b in zip(law, original, strict=True))
    assert (ref.output_head, ref.publish_tile, ref.distribution) == (head, publish, distribution)
    report_path = tmp_path / "temperature-grid-work.json"
    if failure == "write":
        assert not report_path.exists()
        assert not (tmp_path / "residual-peaks-work.json").exists()
        return
    report = json.loads((tmp_path / "residual-peaks-work.json").read_bytes())
    assert report["rows"]["user"] == 1
    for i, arm in enumerate(diag.ARMS.values(), start=1):
        peaks = report["arms"][arm]
        assert peaks["bos"] == [100 * i]
        assert peaks["non_bos"]["max"] == [[7 * i, 9 * i]]
        assert peaks["first_delimiter"]["user"] == [[7 * i, 7 * i, 5 * i]]
    if failure == "extra":
        assert not report_path.exists()
        return
    report = json.loads(report_path.read_bytes())
    assert report["supplemental_head_rows"] == 1
    candidate = report["arms"]["candidate"]
    unit = report["temperatures"].index(1.0)
    assert candidate["eot"]["rows"] == 1 and candidate["eot"]["kl_nats"][unit] > 0
    assert candidate["all_assistant"]["rows"] == 2
    assert candidate["all_assistant"]["kl_nats"][unit] == pytest.approx(float(gate[:, 1].mean()))
