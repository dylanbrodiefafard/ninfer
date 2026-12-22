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


class LockedSets(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.shared, self.a, self.b, self.other = (
            rng.integers(0, 60_000, n).astype("<u4") for n in (200, 300, 300, 300)
        )
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.locks = self.root / "locks"
        known = self.corpus("known", self.other)
        holdout.lock("first", self.corpus("a", self.a), [known], self.locks)
        holdout.lock("second", self.corpus("b", self.b), [known], self.locks)

    def corpus(self, name, body):
        path = self.root / name
        path.mkdir()
        np.concatenate([self.shared, body]).tofile(path / "0.u32")
        (path / "manifest.json").write_text('{"sessions": [{"tokens": "0.u32"}]}')
        return path / "manifest.json"

    def panel(self, cases):
        groups = []
        for name, parts in cases.items():
            ids = np.concatenate(parts)
            ids.tofile(self.root / f"{name}.u32")
            tail = {"name": name, "path": str(self.root / f"{name}.u32"), "length": len(ids)}
            tail["probes"] = [{"pos": len(ids) - 1}]
            prompt = {"prompt": str(self.root / "own.u32"), "prompt_length": 50}
            groups.append({"name": f"g-{name}", **prompt, "continuations": [tail]})
        manifest = self.root / "panel.json"
        manifest.write_text(json.dumps({"groups": groups}))
        return manifest

    def test_refuses_sessions_of_every_set(self):
        new = self.other[::-1]
        manifest = self.panel(
            {
                "own": [self.shared, new],
                "short-piece": [self.shared, new, self.a[:200]],
                "whole": [self.shared, self.a],
                "second-set": [self.shared, self.b],
                "new-reply": [self.shared, self.a[:100], new],
                "other-start": [new[:8], self.shared[8:], self.a],
                "middle": [new, self.b[20:290], new],
            }
        )
        found = holdout.refused(manifest, "", holdout.Locked(self.locks))
        self.assertEqual(found, ["whole", "second-set", "new-reply", "other-start", "middle"])
        holdout.check(manifest, "g-own", self.locks)
        with self.assertRaises(SystemExit):
            holdout.check(manifest, "", self.locks)
        holdout.check_corpus(self.root / "known/manifest.json", self.locks)
        with self.assertRaises(SystemExit):
            holdout.check_corpus(self.root / "b/manifest.json", self.locks)

    def test_missing_or_changed_sets_are_errors(self):
        manifest = self.panel({"own": [self.shared]})
        with self.assertRaises(ValueError):
            holdout.lock("first", manifest, [manifest], self.locks)
        known = self.root / "a/manifest.json"
        with self.assertRaises(ValueError):
            holdout.lock("known-session", known, [known], self.locks)
        with self.assertRaises(FileNotFoundError):
            holdout.check(manifest, "", self.root / "missing")
        listing = self.locks / "sets.json"
        entries = listing.read_text()
        listing.write_text(json.dumps({"first": json.loads(entries)["first"]}))
        with self.assertRaises(ValueError):
            holdout.check(manifest, "", self.locks)
        listing.write_text(entries)
        (self.locks / "second.npz").write_bytes(b"")
        with self.assertRaises(ValueError):
            holdout.check(manifest, "", self.locks)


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
