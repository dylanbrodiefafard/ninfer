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
    tokens = np.array([0, 1, 128822, *diag.TOOL_START, 3], dtype="<u4")
    session = SimpleNamespace(path=path, offset=0, length=len(tokens) - 1)
    roles = np.array([0, 0, 0, 3, 3, 3, 3, 2], dtype=np.uint8)
    grid = diag.TemperatureGrid([session], np.array([0, 1, 2, 6]), {path: tokens}, {path: roles})
    logits = np.array(
        [
            [[2, 1, -1], [1, -1, 0], [1, 0, -1], [5, 1, 0]],
            [[1, 2, -1], [1, -1, 0], [1, -1, -1], [3, 1, 0]],
            [[2, 1, -1], [0, -1, 1], [1, 0, -1], [4, 1, 0]],
        ],
        dtype=np.float64,
    )
    grid.tile(0, *(distribution(torch.tensor(x, dtype=torch.float32)) for x in logits))
    report = grid.report()

    def softmax(x):
        weight = np.exp(x)
        return weight / weight.sum(axis=-1, keepdims=True)

    p = softmax(logits[0])
    for i, (arm, flip) in enumerate((("cal1", 0), ("candidate", 1)), start=1):
        splits = report["arms"][arm]
        for group, rows in dict(
            all_assistant=[0, 1, 2, 3], eot=[0], think_close=[1], tool_start=[2], top1_flip=[flip]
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
                rtol=0,
                atol=2e-7,
            )
    assert not diag.row_classes(tokens, roles, np.array([3, 4, 5])).any()


@pytest.mark.parametrize("write_fails", [False, True])
def test_observer_reuses_the_reference_head_and_residuals(tmp_path, monkeypatch, write_fails):
    role_dir = tmp_path / "evaluation/roles"
    role_dir.mkdir(parents=True)
    monkeypatch.setattr(diag, "V4", tmp_path)
    if write_fails:

        def fail(*_):
            raise OSError("diagnostic disk error")

        monkeypatch.setattr(diag, "write_seal", fail)
    path = tmp_path / "prompt.u32"
    np.array([0, diag.DELIMITERS["user"], diag.DELIMITERS["user"], 3], dtype="<u4").tofile(path)
    np.array([0, 1, 0, 1], dtype=np.uint8).tofile(role_dir / "prompt.u8")
    session = SimpleNamespace(path=path, offset=0, length=3)
    indices = np.array([0, 2])
    ref = SimpleNamespace(distribution=distribution, ref=SimpleNamespace(N_LAYERS=1))
    logits_calls = []
    written = []

    class Spool:
        def write(self, name, row, value):
            written.append((name, row, value))

    def head(states, _sweep):
        return [ref.distribution(logits) for logits in states.values()]

    def dist(logits):
        logits_calls.append(logits)
        return distribution(logits)

    def publish(state, windows, tile, _finite):
        for win in windows:
            state.write("residual", win.lo, tile.residual[win.lo : win.hi])
            state.write("pre", win.lo, tile.residual[win.lo : win.hi, 0, 0])

    ref.distribution, ref.output_head, ref.publish_tile = dist, head, publish
    sweep = SimpleNamespace(offset=0, tokens=session.length)
    states = {v: torch.tensor([[4.0, 1.0], [1.0, 2.0]]) for v in diag.ARMS}
    windows = [SimpleNamespace(lo=lo, hi=hi, session=session) for lo, hi in ((0, 2), (2, 3))]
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
        observed = ref.output_head(states, sweep)
    assert len(logits_calls) == len(states)
    assert len(written) == len(states) * len(windows) * 2
    assert torch.equal(written[-2][2], residual[2:])
    for law, logits in zip(observed, states.values(), strict=True):
        assert all(torch.equal(a, b) for a, b in zip(law, distribution(logits), strict=True))
    assert (ref.output_head, ref.publish_tile, ref.distribution) == (head, publish, dist)
    if write_fails:
        assert not (tmp_path / "temperature-grid-work.json").exists()
        assert not (tmp_path / "residual-peaks-work.json").exists()
        return
    report = json.loads((tmp_path / "residual-peaks-work.json").read_bytes())
    assert report["rows"]["user"] == 1
    for i, arm in enumerate(diag.ARMS.values(), start=1):
        peaks = report["arms"][arm]
        assert peaks["bos"] == [100 * i]
        assert peaks["non_bos_channel_529"] == [9 * i]
        assert peaks["first_delimiter"]["user"] == [[7 * i, 7 * i, 5 * i]]
    report = json.loads((tmp_path / "temperature-grid-work.json").read_bytes())
    assert report["arms"]["candidate"]["eot"] == dict(rows=0, kl_nats=None, entropy_ratio=None)
    assert report["arms"]["candidate"]["all_assistant"]["kl_nats"][4] == 0.0
