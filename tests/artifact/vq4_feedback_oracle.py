"""The FP64 replay of the error feedback of `vq4_encode.encode`, shared by the tests of its formats."""

import numpy as np


def correlated_inputs(rng, columns):
    """The correlation R of inputs that share a few directions, and the factor argument for it."""
    mix = rng.standard_normal((columns, 24)) + 0.5
    moment = mix @ mix.T / 24 + np.eye(columns)
    root = np.sqrt(np.diagonal(moment))
    correlation = moment / np.outer(root, root)
    lower = np.linalg.cholesky(correlation)
    pivots = np.diagonal(lower).copy()
    factor = lower / pivots
    np.fill_diagonal(factor, pivots**2)
    return correlation, factor.astype(np.float32)


def check_feedback_choices(
    encode, source_rows, values, segment_fields, segment_values, scale_per_rms
):
    """Replays the segments in FP64: the target and weights follow from R, L and the later errors.

    ``values`` ``[64, codes, 4]`` holds the values of every code of every book and its twins; the
    other arguments are the format's functions in its test module.
    """
    rng = np.random.default_rng(4)
    rows = source_rows(rng, 3, 768)
    rows[1, 256:512] = 0
    importance = rng.random(768).astype(np.float32) + 0.01
    _, factor = correlated_inputs(rng, 768)
    pivots = np.diagonal(factor).astype(np.float64)
    lower = np.tril(factor.astype(np.float64), -1) + np.eye(768)
    weight = importance / importance.sum(dtype=np.float64) * 768
    root = np.sqrt(weight)
    encoded = encode(rows, importance, threads=2, factor=factor)
    assert np.array_equal(encoded, encode(rows, importance, threads=1, factor=factor))
    for row, segments in zip(rows.astype(np.float64), encoded, strict=True):
        error = np.zeros(768)
        for index in (2, 1, 0):
            own = slice(256 * index, 256 * index + 256)
            block = lower[own, own]
            pull = lower[own.stop :, own].T @ error[own.stop :]
            target = row[own] - np.linalg.solve(block.T, pull) / root[own]
            search = weight[own] * (block**2 @ pivots[own])
            _, books, gains, codes = segment_fields(segments[index].tobytes())
            scale = np.sqrt((search * target**2).sum() / search.sum()) * scale_per_rms
            for ib in range(8):
                x = target[32 * ib : 32 * ib + 32].reshape(8, 1, 1, 1, 4)
                w = search[32 * ib : 32 * ib + 32].reshape(8, 1, 1, 1, 4)
                level = np.arange(5, 9).reshape(4, 1, 1, 1)
                cost = (w * (values * level * scale - x) ** 2).sum(-1)  # [m, gain, book, code]
                total = cost.min(-1).sum(0)
                assert total[gains[ib], books[ib]] <= total.min() * (1 + 1e-4)
                chosen = cost[np.arange(8), gains[ib], books[ib], codes[ib]]
                best = cost[:, gains[ib], books[ib]].min(-1)
                assert (chosen <= best + 1e-4 * total.min()).all()
            stored = np.array([float(v) for v in segment_values(segments[index].tobytes())])
            error[own] = root[own] * (stored - row[own])
