"""The error-feedback encoder's blocks, read back by the independent decoders of the formats."""

import itertools

import numpy as np
import pytest

from tools.artifact.ggml_layouts import encode_iq_lane_tiles_plane
from tools.convert.deepseek_v4_1_flash import expert_inputs, iq_encode
from tools.reference.deepseek_v4_1_flash import codecs, ninfer_decode

E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
CODECS = sorted(iq_encode.CODECS)


def source_rows(rows, columns, seed):
    """Rows with the checkpoint's value set (E2M1 times one power of two per 32 weights) and an
    importance per column that spans several orders of magnitude."""
    rng = np.random.default_rng(seed)
    exponent = np.repeat(rng.integers(-9, -5, (rows, columns // 32)), 32, axis=1)
    values = np.clip(np.rint(rng.normal(size=(rows, columns)) * 2), -7, 7).astype(np.int64)
    x = np.sign(values) * E2M1[np.abs(values)] * np.exp2(exponent)
    return x.astype(np.float32), np.exp(rng.normal(size=columns)).astype(np.float32)


def uncorrelated(columns):
    return np.eye(columns, dtype=np.float32)


def bf16(values):
    return (np.asarray(values, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def from_bf16(words):
    return (words.astype(np.uint32) << 16).view(np.float32)


def codebook(codec):
    """Every value vector of a group of eight at unit scale, in binary64."""
    if codec == "IQ1_M":
        grid = codecs._IQ1S.astype(np.float64)
        return np.concatenate((grid + 0.125, grid - 0.125))
    grid = {"IQ2_XXS": codecs._IQ2XXS, "IQ2_XS": codecs._IQ2XS}[codec].astype(np.float64) / 8
    signs = np.array([s for s in itertools.product((1, -1), repeat=8) if np.prod(s) > 0])
    return (grid[:, None] * signs).reshape(-1, 8)


@pytest.mark.parametrize("codec", CODECS)
def test_each_group_holds_its_best_entry(codec):
    """Without correlation, no other entry and sign pattern of the format improves any group."""
    x, importance = source_rows(1, 256, 5)
    blocks = iq_encode.encode(codec, x, importance, uncorrelated(256), threads=2)
    got = codecs.decode(codec, blocks).reshape(256).astype(np.float64)
    entries = codebook(codec)
    levels = np.unique(np.abs(entries).round(9))
    stretches = np.linspace(0.75, 1, 101)
    ratio = np.empty((32, len(stretches)))
    for g in range(32):
        group = slice(8 * g, 8 * g + 8)
        target, value, weight = x[0, group], got[group], importance[group]
        # The group's scale is the one that puts its decoded values on the codebook.
        scale = next(
            s
            for s in np.abs(value).min() / levels
            if np.isclose(entries * s, value, rtol=1e-6).all(axis=1).any()
        )
        # The row was stretched by one common factor after its entries were chosen.
        overlap, energy = entries @ (weight * target), entries**2 @ weight
        for i, stretch in enumerate(stretches):
            s = scale * stretch
            best = (s * s * energy - 2 * s * overlap).min() + target**2 @ weight
            ratio[g, i] = ((value * stretch - target) ** 2 @ weight) / best
    assert ratio.max(axis=0).min() < 1.001


@pytest.mark.parametrize("codec", CODECS)
def test_blocks_are_valid_and_deterministic(codec):
    x, importance = source_rows(70, 512, 7)
    x[3, 256:] = 0
    x[4, :8] = 0
    importance[40:80] = 0
    factor = uncorrelated(512)
    blocks = iq_encode.encode(codec, x, importance, factor, threads=5)
    assert blocks.shape == (70, 2, codecs.BLOCK[codec][0])
    np.testing.assert_array_equal(
        blocks[:64], iq_encode.encode(codec, x[:64], importance * 2.0**20, factor, threads=1)
    )
    got = codecs.decode(codec, blocks).reshape(x.shape)
    assert np.isfinite(got).all() and not got[3, 256:].any()
    plane = encode_iq_lane_tiles_plane(blocks[:64], "GGML_" + codec)
    np.testing.assert_array_equal(
        ninfer_decode.PLANE_DECODERS["GGML_" + codec](plane, 64, 512).view(np.uint32),
        got[:64].view(np.uint32),
    )
    source = (importance * x.astype(np.float64) ** 2).sum(axis=1)
    np.testing.assert_allclose((importance * x * got.astype(np.float64)).sum(1), source, rtol=2e-3)


def correlated_inputs(rows, columns, seed):
    """Inputs with a strong common part of low rank, as BF16 words."""
    rng = np.random.default_rng(seed)
    mix = np.random.default_rng(99).normal(size=(24, columns))
    return bf16(rng.normal(size=(rows, 24)) @ mix / 4 + rng.normal(size=(rows, columns)))


@pytest.mark.parametrize("codec", CODECS)
def test_feedback_lowers_the_output_error_of_unseen_inputs(codec):
    x, _ = source_rows(64, 512, 11)
    train, test = correlated_inputs(4096, 512, 1), from_bf16(correlated_inputs(2048, 512, 2))
    moment = iq_encode.input_moment(train, np.ones(len(train), np.float32))
    importance = (np.diagonal(moment) / len(train)).astype(np.float32)
    want = test @ x.T

    def output(factor):
        blocks = iq_encode.encode(codec, x, importance, factor, threads=4)
        return test @ codecs.decode(codec, blocks).reshape(x.shape).T

    plain = output(uncorrelated(512))
    fed_back = output(iq_encode.correlation_factor(moment, 0.1))
    assert ((fed_back - want) ** 2).sum() < 0.6 * ((plain - want) ** 2).sum()
    # The encoded matrix does not shrink its output.
    assert abs((fed_back * want).sum() / (want**2).sum() - 1) < 0.02


def test_correlation_factor_reproduces_the_damped_correlation():
    rows = correlated_inputs(300, 192, 3)
    weight = np.random.default_rng(4).uniform(size=300).astype(np.float32)
    x = from_bf16(rows).astype(np.float64)
    want = (x * weight[:, None]).T @ x
    moment = iq_encode.input_moment(rows, weight)
    np.testing.assert_allclose(moment, np.tril(want), atol=1e-4 * np.abs(want).max())
    scale = np.sqrt(np.diagonal(want))
    correlation = 0.8 * want / scale / scale[:, None] + 0.2 * np.eye(192)
    factor = iq_encode.correlation_factor(moment, 0.2).astype(np.float64)
    lower = np.tril(factor, -1) + np.eye(192)
    np.testing.assert_allclose(
        lower @ np.diag(np.diagonal(factor)) @ lower.T, correlation, atol=1e-5
    )
    assert not np.triu(factor, 1).any()


def test_down_moment_uses_the_expert_activation():
    rng = np.random.default_rng(6)
    rows = bf16(rng.normal(size=(100, 128)))
    gate, up = (rng.normal(size=(64, 128)).astype(np.float32) for _ in range(2))
    x = from_bf16(rows).astype(np.float64)
    g = np.minimum(x @ gate.T, 10)
    hidden = g / (1 + np.exp(-g)) * np.clip(x @ up.T, -10, 10)
    weight = rng.uniform(size=100).astype(np.float32)
    want = np.tril((hidden * weight[:, None]).T @ hidden)
    got = iq_encode.down_moment(rows, weight, gate, up)
    np.testing.assert_allclose(got, want, atol=1e-5 * np.abs(want).max())


def test_row_weights_follow_shares_and_kinds():
    workloads = np.array(["a"] * 10 + ["b"] * 5 + [""] * 3)
    kinds = np.array(["context"] * 4 + ["text"] * 14)
    early = expert_inputs.row_weights(workloads, kinds, {"a": 3.0, "b": 1.0}, 0)
    late = expert_inputs.row_weights(workloads, kinds, {"a": 3.0, "b": 1.0}, 39)
    for weight in (early, late):
        assert not weight[15:].any()
        assert weight[weight > 0].mean() == pytest.approx(1)
    assert early[4:10].sum() / early[:4].sum() == pytest.approx(4)
    assert not late[:4].any()
    assert late[4:10].sum() / late[10:15].sum() == pytest.approx(3)


def test_statistics_exclude_sessions_and_group_rows_by_expert(tmp_path, monkeypatch):
    columns = 64
    monkeypatch.setattr(expert_inputs, "HIDDEN", columns)
    monkeypatch.setattr(expert_inputs, "INTERMEDIATE", 64)
    rng = np.random.default_rng(8)
    rows = bf16(rng.normal(size=(60, columns)))
    pairs = sorted((int(e), t) for t in range(60) for e in rng.choice(384, 6, replace=False))
    capture = tmp_path / "capture"
    capture.mkdir()
    np.savez(
        capture / "L00.npz",
        x=rows,
        tok=np.array([t for _, t in pairs], np.int32),
        exp=np.array([e for e, _ in pairs], np.int16),
    )
    weight = np.repeat([1.0, 0.0, 2.0], [20, 25, 15])
    output = tmp_path / "statistics"
    output.mkdir()
    digests = expert_inputs.build_layer(capture, output, 0, weight)
    assert set(digests) == {
        f"layer-00/{name}.npy" for name in ("gate_up", "inputs", "offsets", "order", "weight")
    }
    layer = expert_inputs.LayerInputs(output, 0)
    kept = np.r_[0:20, 45:60]
    np.testing.assert_array_equal(layer.rows, rows[kept])
    for expert in range(384):
        own = layer.order[layer.offsets[expert] : layer.offsets[expert + 1]]
        assert sorted(kept[own]) == [t for e, t in pairs if e == expert and t in kept]
    gate, up = (rng.normal(size=(64, columns)).astype(np.float32) for _ in range(2))
    routed = np.diff(layer.offsets)
    for expert in (int(np.argmax(routed)), int(np.argmin(routed))):
        factor = layer.down_factor(expert, gate, up)
        assert np.isfinite(factor).all() and (np.diagonal(factor) > 0).all()


def test_invalid_inputs_are_rejected():
    x, importance = source_rows(1, 256, 1)
    factor = uncorrelated(256)
    with pytest.raises(ValueError, match="divisible"):
        iq_encode.encode("IQ2_XS", x[:, :128], importance[:128], factor, threads=1)
    with pytest.raises(ValueError, match="importance"):
        iq_encode.encode("IQ2_XS", x, -importance, factor, threads=1)
    with pytest.raises(ValueError, match="factor"):
        iq_encode.encode("IQ2_XS", x, importance, np.zeros_like(factor), threads=1)
    with pytest.raises(ValueError, match="positive definite"):
        iq_encode.correlation_factor(np.zeros((64, 64)), 0.1)
    x[0, 5] = np.nan
    with pytest.raises(ValueError, match="finite"):
        iq_encode.encode("IQ2_XS", x, importance, factor, threads=1)
