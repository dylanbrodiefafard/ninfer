import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from compare_confidence import ARMS, compare


def panel(wall_ms):
    data = []
    for i in range(16):
        width = dict(c=1, helper=False, k=1, draft_k=1)
        for batch in range(i * 32, (i + 1) * 32):
            data += [
                dict(
                    type="round",
                    batch=batch,
                    id=i,
                    published=2,
                    extent=1,
                    draft_extent=1,
                    accepted=1,
                    full_walk=True,
                    **width,
                ),
                dict(
                    type="timing",
                    batch=batch,
                    replay_ms=2,
                    wall_ms=wall_ms,
                    tail_misses=0,
                    valid=True,
                    **width,
                ),
            ]
        data.append(dict(type="request", id=i, wave=i, output_tokens=65, outcome=0))
    return data


def write(path, data):
    path.write_text("".join(json.dumps(r) + "\n" for r in data), encoding="utf-8")


class ConfidenceABBA(unittest.TestCase):
    def test_wall_effect_requires_complete_representative_panel(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for arm in ARMS:
                (root / arm).mkdir()
                for genre in ("code", "prose"):
                    write(root / arm / f"c1-{genre}.spec.jsonl", panel(5 if arm[0] == "A" else 4))

            def run(status):
                stream = io.StringIO()
                with redirect_stdout(stream):
                    self.assertEqual(compare(root, False), status)
                return [json.loads(line) for line in stream.getvalue().splitlines()]

            # Device times are identical. A 5 -> 4 ms common-boundary wall time is a 25% gain.
            for cell in run(0):
                self.assertEqual(cell["full_wall"]["delta_pct"], 25)
            path = root / "B1" / "c1-prose.spec.jsonl"
            good = panel(4)
            for label, data in (
                ("missing timing", good[:1] + good[2:]),
                ("duplicate timing", good[:2] + good[1:]),
                ("missing batch", good[2:]),
                ("invalid timing", [good[0], good[1] | {"valid": False}, *good[2:]]),
                ("short wave", [*good[2:64], good[64] | {"output_tokens": 63}, *good[65:]]),
            ):
                with self.subTest(label=label):
                    write(path, data)
                    [cell] = run(2)
                    self.assertEqual(cell["status"], "inconclusive")
                    self.assertNotIn("full_wall", cell)
