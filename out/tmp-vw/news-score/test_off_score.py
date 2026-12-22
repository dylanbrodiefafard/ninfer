"""CPU tests of the thinking-off panel and report: run with the measurement venv's Python, no GPU."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import news_panel
import off_panel as panel
import off_report as report

META = {"try": "t", "turn": 1, "last": False, "origin": "hosted"}


class Probes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = news_panel.Text()

    def probes(self, turn, end=panel.EOS):
        encoded = self.text.fast.backend_tokenizer.encode(turn, add_special_tokens=False).ids
        row = [7, 7, 7, *encoded, end]
        found = panel.turn_probes(self.text, row, 3, len(row), META)
        for p in found:
            if p["kind"] in ("end", "opener") or p["wrote"] == "call":
                self.assertEqual(row[p["pos"] + 1], p["target"], p)
        self.assertEqual(len({p["pos"] for p in found}), len(found))
        return [(p["kind"], p["wrote"]) for p in found]

    def test_kinds(self):
        call = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"bash\">\n</｜DSML｜ calls>"  # fmt: skip
        self.assertEqual(self.probes(call), [("start", "call"), ("opener", "call")])
        self.assertEqual(
            self.probes("One.\n\nTwo." + call),
            [
                ("start", "prose"),
                ("end", "prose"),
                ("open", "prose"),
                ("end", "call"),
                ("open", "call"),
            ],
        )
        self.assertEqual(self.probes("Done."), [("start", "prose"), ("end", "stop")])
        self.assertEqual(
            self.probes("So.", panel.THINK_CLOSE), [("start", "prose"), ("end", "stop")]
        )


class Report(unittest.TestCase):
    def test_probabilities(self):
        def law(target, eos=1e-12, tc=1e-12):
            return {"full": {"target": math.log(target), "eos": math.log(eos), "tc": math.log(tc)}}

        merged = {"probes": {}, "head": {}}
        for pos, kind, wrote, last, part, head in (
            (4, "start", "prose", False, None, law(0.7, 0.1)),
            (8, "end", "prose", False, 0, law(0.5, 0.1, 0.1)),
            (9, "open", "prose", False, 0, law(0.4)),
            (12, "end", "stop", False, 1, law(0.3, 0.3)),
        ):
            probe = dict(META, pos=pos, kind=kind, wrote=wrote, last=last, group="turn-t", seq="s")
            merged["probes"][f"s@{pos}"] = probe | ({} if part is None else {"part": part})
            merged["head"][f"s@{pos}"] = head
        rows = report.decisions(["full"], merged)
        chance = {k: v[1]["full"] for k, v in rows.items()}
        self.assertAlmostEqual(chance["turn", "middle", "t", 1, None], 0.2)
        self.assertAlmostEqual(chance["turn", "leave", "t", 1, 0], 0.4)
        self.assertAlmostEqual(chance["turn", "leave", "t", 1, 1], 0.3)

    def test_join_needs_disjoint_groups_and_equal_arms(self):
        def write(name, group, arms):
            path = self.dir / name
            path.write_text(json.dumps({
                "arms": arms, "arm_specs": arms, "panel_identity": name, "completed_groups": [group],
                "group_order": [group], "probes": {name: {}}, "head": {name: {}}, "errors": {},
            }))  # fmt: skip
            return path

        with tempfile.TemporaryDirectory() as scratch:
            self.dir = Path(scratch)
            a = write("a", "served-a-f", ["full"])
            arms, joined = report.join([a, write("b", "served-b-g", ["full"])])
            self.assertEqual((arms, set(joined["probes"])), (["full"], {"a", "b"}))
            for other in (write("c", "served-a-f", ["full"]), write("d", "x", ["packed"])):
                with self.assertRaises(SystemExit):
                    report.join([a, other])

    def test_interval_resamples_tries(self):
        self.assertEqual(report.interval({"a": [1.0, 1.0], "b": [1.0]}), (1, 1, 1))


if __name__ == "__main__":
    unittest.main()
