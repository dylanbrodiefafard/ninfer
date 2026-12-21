"""Capture the scores used by the reference index without changing its rank operation."""

import numpy as np
from backend_policy import capture_key, index_margin


class IndexCapture:
    def __init__(self, reduce, probes, first, ratio):
        self.reduce = reduce
        self.first, self.ratio = first, ratio
        self.parts = {row: [] for row in probes}
        self.visible = None
        self.lo = 0

    def __call__(self, dots, weights, rows, visible):
        scores = self.reduce(dots, weights, rows, visible)
        # The reference reuses one visibility tensor across key tiles of each query tile.
        # At the index ratios (1 and 2), if keys exist it scores every query tile in order.
        if visible is not self.visible:
            if self.visible is not None:
                self.lo += len(self.visible)
            self.visible = visible
        for row, parts in self.parts.items():
            i = row - self.lo
            if 0 <= i < len(visible):
                upper = (self.first + row + 1) // self.ratio
                if int(visible[i, 0]) != upper:
                    raise ValueError("index score tiles disagree with probe positions")
                ids = rows[0 if len(rows) == 1 else i]
                eligible = (ids >= 0) & (ids < upper)
                parts.append((ids[eligible].cpu().numpy(), scores[i, eligible].cpu().numpy()))
        return scores

    def finish(self, selected):
        evidence = {}
        for row, parts in self.parts.items():
            visible = (self.first + row + 1) // self.ratio
            if visible and not parts:
                raise ValueError("missing index scores for a visible probe")
            ids, scores = (
                tuple(np.concatenate(xs) for xs in zip(*parts, strict=True))
                if parts
                else (np.empty(0, np.int64), np.empty(0, np.float32))
            )
            if len(np.unique(ids)) != len(ids) or not np.isfinite(scores).all():
                raise ValueError("invalid eligible index rows or scores")
            width = selected.shape[-1]
            ranked = np.lexsort((ids, -scores))
            actual = selected[row].cpu().numpy()
            if not np.array_equal(np.sort(ids[ranked[:width]]), np.sort(actual[actual >= 0])):
                raise ValueError("device index selection disagrees with its scores and row-ID ties")
            cutoff, next_score, near = None, None, []
            if len(ids) > width:
                cutoff = float(scores[ranked[width - 1]])
                next_score = float(scores[ranked[width]])
                delta = scores.astype(np.float64) - cutoff
                within = np.abs(delta) <= index_margin(cutoff, next_score)
                near = [[int(i), float(d)] for i, d in zip(ids[within], delta[within], strict=True)]
            evidence[row] = {
                "eligible": len(ids),
                "cutoff": cutoff,
                "next_score": next_score,
                "near": near,
            }
        return evidence


def require_head_cutoffs(report):
    for key in report["probe_order"]:
        for arm in report["arms"]:
            head = report["head"][key].get(arm, {})
            winner, near = head.get("argmax"), head.get("argmax_near")
            if type(winner) is not int or not isinstance(near, list) or winner not in near:
                raise ValueError(f"{arm}|{key}: missing head cutoff evidence")


def near_rows(evidence, rows, visible, width, all_visible):
    if not isinstance(evidence, dict) or evidence.keys() != {
        "eligible",
        "cutoff",
        "next_score",
        "near",
    }:
        raise ValueError("incomplete index cutoff evidence")
    count, cutoff, next_score, near = (
        evidence[k] for k in ("eligible", "cutoff", "next_score", "near")
    )
    if (
        type(count) is not int
        or not 0 <= count <= visible
        or len(rows) != min(width, count)
        or (all_visible and count != visible)
    ):
        raise ValueError("invalid index eligibility or selected count")
    if count <= width:
        if cutoff is not None or next_score is not None or near:
            raise ValueError("unpruned index has cutoff scores")
        return set(), False
    if (
        not all(type(v) in (int, float) and np.isfinite(v) for v in (cutoff, next_score))
        or next_score > cutoff
    ):
        raise ValueError("pruned index lacks valid rank k and k+1 scores")
    band = index_margin(cutoff, next_score)
    ids = {row for row, _ in near}
    rejected = [delta for row, delta in near if row not in rows]
    if (
        len(ids) != len(near)
        or not any(row in rows and delta == 0 for row, delta in near)
        or not rejected
        or max(rejected) != next_score - cutoff
        or any(
            type(row) is not int
            or not 0 <= row < visible
            or not abs(delta) <= band
            or (delta > 0 and row not in rows)
            or (delta < 0 and row in rows)
            for row, delta in near
        )
    ):
        raise ValueError("invalid index cutoff margin evidence")
    return ids, True


def iter_index_cutoffs(report, data):
    """Yield validated index captures in probe, layer, arm order."""
    topk, sel = data["topk"], data["sel"]
    arms, keys = report["arms"], report["probe_order"]
    layers, ratios, width = report["topk_layers"], report["index_ratios"], report["topk_width"]
    if (
        not layers
        or len(layers) != len(ratios)
        or {str(layer) for layer in layers} != ratios.keys()
        or len(set(arms)) != len(arms)
        or width <= 0
        or topk.shape != (len(arms), len(keys), len(layers), width)
        or topk.dtype.kind != "i"
        or sel.shape != (len(arms), len(keys), report["layers"], 3)
    ):
        raise ValueError("invalid index layer inventory or capture arrays")
    decoder, evidence = report["decoder_first"], report.get("topk_evidence")
    if not isinstance(evidence, dict):
        raise ValueError("missing index cutoff evidence")
    captured = 0
    for i, key in enumerate(keys):
        p = report["probes"][key]
        for j, layer in enumerate(layers):
            visible = (p["pos"] + 1) // ratios[str(layer)]
            skipped = (
                layer >= decoder
                and p["seq"] == p["group"]
                and p["pos"] < report["replay_from"].get(p["group"], 0)
            )
            full = set()
            for a, arm in enumerate(arms):
                ident = capture_key(arm, key, layer)
                row, stat = topk[a, i, j], sel[a, i, layer]
                if skipped:
                    if not (row == -1).all() or not np.isnan(stat).all():
                        raise ValueError("unexpected index capture in skipped replay rows")
                    continue
                rows = set(row[row >= 0].tolist())
                if (
                    (row < -1).any()
                    or len(rows) != np.count_nonzero(row >= 0)
                    or any(v >= visible for v in rows)
                ):
                    raise ValueError("duplicate or noncausal index row")
                if ident not in evidence:
                    raise ValueError(f"{ident}: missing index cutoff evidence")
                margin, pruned = near_rows(evidence[ident], rows, visible, width, layer <= decoder)
                if arm == "full":
                    full = rows
                overlap = len(rows & full) / len(full) if full else np.nan
                if not np.array_equal(
                    stat,
                    np.array([overlap, len(rows), 0 in rows], dtype=stat.dtype),
                    equal_nan=True,
                ):
                    raise ValueError("index diagnostics disagree with selected rows")
                captured += 1
                yield ident, arm, layer, rows, margin, pruned
    if len(evidence) != captured:
        raise ValueError("unexpected index cutoff evidence")
