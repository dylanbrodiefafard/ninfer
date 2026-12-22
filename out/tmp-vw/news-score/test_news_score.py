"""CPU tests of the News panel and report: run with the measurement venv's Python, no GPU."""

import json
import tempfile
import unittest
from pathlib import Path

import c3panel
import holdout
import news_panel as panel
import news_report as report
import numpy as np

LIST = "Protesters gathered, throwing stones, setting fires and fireworks"


def tokens(path):
    return np.fromfile(path, dtype="<u4").tolist()


class LockedHoldout(unittest.TestCase):
    def test_refuses_holdout_starts_and_accepts_shared_prompts(self):
        rng = np.random.default_rng(0)
        shared, locked, other = (rng.integers(0, 60_000, n).astype("<u4") for n in (200, 300, 300))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for part, body in (("evaluation", locked), ("calibration", other)):
                (root / part).mkdir()
                np.concatenate([shared, body]).tofile(root / part / "0.u32")
                (root / part / "manifest.json").write_text('{"sessions": [{"tokens": "0.u32"}]}')
            whole = np.concatenate([shared, locked])
            cases = {
                "own": (np.concatenate([shared, other[::-1]]), 250),
                "whole": (whole, 450),
                "cut": (whole[:400], 350),
                "new-reply": (np.concatenate([whole[:300], other]), 350),
                "scored-in-start": (np.concatenate([shared, other[::-1]]), 100),
            }
            groups = []
            for name, (ids, first) in cases.items():
                ids.tofile(root / f"{name}.u32")
                tail = {"name": name, "path": str(root / f"{name}.u32"), "length": len(ids)}
                tail["probes"] = [{"pos": first}]
                prompt = {"prompt": str(root / "own.u32"), "prompt_length": 50}
                groups.append({"name": f"g-{name}", **prompt, "continuations": [tail]})
            manifest = root / "panel.json"
            manifest.write_text(json.dumps({"groups": groups}))
            found = holdout.refused(manifest, "", holdout.Holdout(root))
            self.assertEqual(found, ["whole", "cut", "new-reply", "scored-in-start"])
            holdout.check(manifest, "g-own", root)
            with self.assertRaises(SystemExit):
                holdout.check(manifest, "", root)
            with self.assertRaises(FileNotFoundError):
                holdout.check(manifest, "g-own", root / "missing")


class Cut(unittest.TestCase):
    def test_prefix_frame_and_actor(self):
        w = panel.WEAPONS
        for tail, actual in {
            f", and using {w}": "protesters",
            f", using {w}, and": "protesters",
            f"; police used {w}": "police",
            f", with police using {w}": "police",
            f" and facing {w}": "nobody",
            f", with {w} used": "nobody",
            f"; {w} were used": "nobody",
        }.items():
            self.assertEqual(panel.cut(LIST + tail), (LIST, "participle", actual), tail)
        finite = "Protesters threw stones and set fires"
        self.assertEqual(panel.cut(f"{finite} and used {w}."), (finite, "finite", "protesters"))
        start = "Protesters threw stones."
        self.assertEqual(panel.cut(f"{start} Water cannon was used"), (start, "sentence", "nobody"))

    def test_unusable_drafts(self):
        w = panel.WEAPONS
        for text in (
            "Protesters threw stones.",
            f"Protesters threw stones as six officers were hurt; {w} were used",
            f'Protesters gathered, throwing stones and chanting \\"Death,\\" while {w} were used',
        ):
            self.assertIsNone(panel.cut(text), text)


class Panel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = panel.Text()

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.out = Path(scratch.name)

    def check(self, groups, close):
        """Every stream extends its prompt, and its probes name exactly its own next tokens."""
        (self.out / "manifest.json").write_text(json.dumps({"groups": groups}))
        c3panel.panel_probes(c3panel.read_groups(self.out / "manifest.json", ""))
        for group in groups:
            prompt = tokens(group["prompt"])
            self.assertEqual(len(prompt), group["prompt_length"])
            starts = {}
            for stream in group["continuations"]:
                row, probes = tokens(stream["path"]), stream["probes"]
                self.assertEqual(row[: len(prompt)], prompt)
                self.assertEqual([row[p["pos"] + 1] for p in probes], [p["target"] for p in probes])
                self.assertEqual(probes[-1]["pos"], stream["length"] - 2)
                self.assertGreaterEqual(probes[0]["pos"], len(prompt))
                self.assertEqual(
                    self.text.fast.backend_tokenizer.decode(row[probes[0]["pos"] + 1 :]),
                    probes[0]["wording"],
                )
                shared = row[: probes[0]["pos"] + 1]
                self.assertEqual(starts.setdefault(probes[0]["prefix"], shared), shared)
                self.assertEqual(shared.count(panel.THINK_CLOSE), 1)
            self.assertEqual(len(starts), close or len(starts))

    def test_off_panel(self):
        groups, _ = panel.build_off(self.text, self.out)
        self.assertEqual([g["prompt_length"] for g in groups], [609, 609])
        self.check(groups, None)

    def test_reasoned_panel(self):
        for arm, label, name in (
            ("think-schema", "protesters", "00"),
            ("think-plain", "nobody", "01"),
            ("think-schema-high", "protesters", "02"),
        ):
            path = self.out / f"draws/03u4n/{arm}/{name}.json"
            path.parent.mkdir(parents=True)
            content = json.dumps({"international_summary": f"{LIST}, and using {panel.WEAPONS}."})
            path.write_text(
                json.dumps(
                    {"content": content, "reasoning": "Let me think.", "answer": {"label": label}}
                )
            )
        groups, _ = panel.build_reasoned(self.text, self.out, self.out / "draws/03u4n", 8)
        self.assertEqual([g["replay"] for g in groups], [False, False])
        self.check(groups, 1)


class Report(unittest.TestCase):
    def test_pairing_and_log_odds(self):
        arms = ["full", "packed"]
        merged = {"probes": {}, "head": {}, "errors": {}}
        for prefix in range(2):
            for who, scores in {
                "protesters": (-2.0, -1.0),
                "nobody": (-1.0, -1.0),
                "police": (-3.0, -3.0),
            }.items():
                for token, settles in ((0, True), (1, False)):
                    key = f"{prefix}{who}@{token}"
                    merged["probes"][key] = {
                        "seq": f"{prefix}{who}", "prefix": prefix, "label": who, "token": token,
                        "settles": settles, "frame": "finite", "origin": "x",
                    }  # fmt: skip
                    merged["head"][key] = {
                        arm: {"target": score if settles else -9.0 * (who == "nobody")}
                        for arm, score in zip(arms, scores, strict=True)
                    }
        _, odds = report.log_odds(arms, merged, phrase=False)
        rest = np.log(np.exp(-1) + np.exp(-3))
        for prefix in range(2):
            self.assertAlmostEqual(odds["full"][prefix], -2 - rest)
            self.assertAlmostEqual(odds["packed"][prefix], -1 - rest)
        _, phrase = report.log_odds(arms, merged, phrase=True)
        self.assertAlmostEqual(phrase["full"][0], -2 - np.log(np.exp(-10) + np.exp(-3)))
        mean, low, high, up = report.interval([1.0, 1.0])
        self.assertEqual((mean, low, high, up), (1, 1, 1, 2))


if __name__ == "__main__":
    unittest.main()
