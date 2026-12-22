#!/usr/bin/env python3
"""Write the workload of the overlap probe: pack B's codecs and owners per layer, and token routes.

workload.py OUTPUT. Run it with out/sol/speed-after-b/py.sh from that folder: it uses the owners that
the study's planner chooses for B (spare-2/bm-plus-1gb-downs.json) and its expert shares, which are
aggregate counts. Owners come from one half of the tasks and routes from the other. A token's six
experts are drawn without replacement by share, independently of its neighbours'. Layout: overlap_common.h, Workload.
"""

import contextlib
import io
import sys
from pathlib import Path

import numpy as np

STUDY = "/ssdpool2nvme/local_llm/ninfer-dylan/out/sol/speed-after-b"
# Order of ops::IqExpertCodec.
CODECS = ["iq1_m", "iq2_xxs", "iq2_xs", "mxfp4", "mxb3", "vq4b6", "vq4b7"]
EXPERTS, WIDTHS, PREFILL, ENCODER = 320, (5, 13), 4096, 20


def main() -> None:
    study: dict = {}
    source = Path(f"{STUDY}/model.py").read_text().split('if __name__ == "__main__"')[0]
    with contextlib.redirect_stdout(io.StringIO()):
        exec(source, study)
        world = study["world"]("B", "A")
        share = study["test_share"](world, "B")
    names = study["F"]
    gate, down, card = (np.full((40, EXPERTS), -1, np.int32) for _ in range(3))
    dense = np.zeros((40, EXPERTS))
    for layer in range(40):
        rows = np.flatnonzero(world["codecs"][0][layer] >= 0)
        assert 6 <= len(rows) <= EXPERTS, len(rows)
        n = len(rows)
        for plane, out in ((0, gate), (1, down)):
            out[layer, :n] = [CODECS.index(names[c]) for c in world["codecs"][plane][layer][rows]]
        card[layer, :n] = world["card"][layer][rows]
        dense[layer, :n] = share[layer][rows]
    rng = np.random.default_rng(20261222)

    def routes(layers: int, columns: int) -> np.ndarray:
        picked = []
        for layer in range(layers):
            with np.errstate(divide="ignore"):
                keys = np.log(dense[layer]) + rng.gumbel(size=(columns, EXPERTS))
            picked.append(np.argsort(-keys, axis=1)[:, :6].astype(np.int32))
        return np.stack(picked)

    parts = [gate, down, card, *(routes(40, t) for t in WIDTHS), routes(ENCODER, PREFILL)]
    with open(sys.argv[1], "wb") as file:
        file.writelines(part.astype("<i4").tobytes() for part in parts)
    for t, r in zip((*WIDTHS, PREFILL), parts[3:], strict=True):
        owner = np.take_along_axis(card[: len(r), None, :], r, axis=2)
        distinct = [
            np.mean([len(np.unique(r[y][owner[y] == k])) for y in range(len(r))]) for k in range(3)
        ]
        taken = [float((owner == k).mean()) for k in range(3)]
        print(
            f"{t} columns: share of routes 5090/Hot/Cold {np.round(taken, 3).tolist()}, "
            f"distinct experts per layer {np.round(distinct, 1).tolist()}"
        )


main()
