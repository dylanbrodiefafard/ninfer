"""CPU-only contract checks; fixtures are synthetic and leave no files behind."""

import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import engine_score as score


class ScoreTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.write_ids("a.u32", [0, 1, 4, 5])
        self.write_ids("b.u32", [0, 7, 8, 9])
        self.write_ids("c.u32", [0, 7, 8, 9, 10, 1, 128822, 12])
        self.manifest = {
            "groups": [
                {
                    "name": "a",
                    "prompt": str(self.root / "a.u32"),
                    "prompt_length": 4,
                    "replay": False,
                    "continuations": [],
                    "probes": [{"pos": 0, "target": 1, "label": "eot"}],
                },
                {
                    "name": "b",
                    "prompt": str(self.root / "b.u32"),
                    "prompt_length": 4,
                    "replay": True,
                    "continuations": [
                        {
                            "name": "b1",
                            "path": str(self.root / "c.u32"),
                            "length": 8,
                            "probes": [
                                {"pos": 5, "target": 128822, "label": "think_close"},
                                {"pos": 4, "target": 1, "label": "d2_eos"},
                            ],
                        }
                    ],
                },
            ]
        }

    def write_ids(self, name, ids):
        (self.root / name).write_bytes(struct.pack(f"<{len(ids)}I", *ids))

    def panel(self):
        return score.parse_panel(self.manifest, self.root)

    def reference(self, panel):
        record = {"arms": ["full", "packed"], "backend": "cuda", "probes": {}, "head": {}}
        for p in panel.probes:
            record["probes"][p.key] = vars(p)
            record["head"][p.key] = {
                arm: dict.fromkeys(score.FIELDS, value)
                for arm, value in (("full", -2.0), ("packed", -6.0))
            }
        return record

    def test_positions_and_teacher_forced_suffix(self):
        panel = self.panel()
        (first,) = json.loads(panel.payloads["full"])
        (second,) = json.loads(panel.payloads["replay"])
        self.assertEqual(first[0][1], [[0, [1, 128822, 128825, 1]]])
        self.assertEqual(
            second,
            [
                [[0, 7, 8, 9], []],
                [
                    [
                        [10, 1, 128822, 12],
                        [[4, [1, 128822, 128825, 1]], [5, [1, 128822, 128825, 128822]]],
                    ]
                ],
            ],
        )
        self.assertEqual(panel.workload, [[0, 4, 0, 0, 0], [1, 4, 1, 2, 2]])
        self.assertEqual(panel.index, [[0, 0, 0, 0], [1, 1, 4, 0], [1, 1, 5, 1]])
        self.manifest["groups"][1]["continuations"][0]["probes"][0]["target"] = 1
        with self.assertRaisesRegex(score.Invalid, "next token"):
            self.panel()

    def test_replay_probe_outside_tail_and_wrong_prefix(self):
        self.write_ids("c.u32", [0, 7, 6, 9, 10, 1, 128822, 12])
        with self.assertRaisesRegex(score.Invalid, "different prompt prefix"):
            self.panel()
        self.write_ids("a.u32", [1] * 130)
        self.manifest["groups"] = [
            self.manifest["groups"][0] | {"prompt_length": 130, "replay": True}
        ]
        with self.assertRaises(score.Invalid):
            self.panel()

    def test_reference_join_covers_exact_panel(self):
        panel = self.panel()
        ref = self.reference(panel)
        key = panel.probes[0].key
        fragment = ref | {k: {key: ref[k].pop(key)} for k in ("head", "probes")}
        self.assertEqual(
            score.read_reference(panel, [ref, fragment]),
            {i: [[-2.0] * 4, [-6.0] * 4] for i in range(3)},
        )
        self.assertEqual(list(score.read_reference(panel, [ref], allow_missing=True)), [1, 2])
        with self.assertRaisesRegex(score.Invalid, "cover every probe"):
            score.read_reference(panel, [ref])
        full_only = deepcopy(fragment)
        full_only["arms"] = ["full"]
        del full_only["head"][key]["packed"]
        packed_only = deepcopy(fragment)
        packed_only["arms"] = ["packed"]
        del packed_only["head"][key]["full"]
        self.assertEqual(
            list(score.read_reference(panel, [ref, full_only, packed_only], allow_missing=True)),
            [1, 2],
        )
        fragment["head"][key]["full"]["tc"] = -1.0
        with self.assertRaisesRegex(score.Invalid, "conflicting duplicate"):
            score.read_reference(panel, [ref, fragment, self.reference(panel)])

    def visits(self, panel):
        seals = [(dict(size=100, sha256=str(i) * 64), [i] * 32) for i in range(3)]
        visits = []
        for value, arm in [(-10.0, 0), (-9.0, 0), (-8.0, 1), (-7.0, 2)]:
            artifact, seal = seals[arm]
            responses = {
                mode: [0.1, [2, 46407, [10, 20, 30], arm], [[0.2, [[value] * 4] * n]]]
                for mode, n in (("full", 1), ("replay", 2))
            }
            visits.append(
                score.receipt(panel, responses, [artifact, [1], [2]], dry=False, seal=seal)
            )
        return seals, visits

    def test_point_statistics_and_noise_floor(self):
        panel = self.panel()
        ref = score.read_reference(panel, [self.reference(panel)])
        seals, visits = self.visits(panel)
        report = score.compare(panel, ref, *visits, seals=seals, boots=40)
        self.assertEqual(report["per_probe"]["floor"], [[1.0] * 4] * 3)
        self.assertEqual(report["per_probe"]["calibration"]["c2_minus_packed"], [[-4.0] * 4] * 3)
        eos = report["cells"]["eos/target"]
        self.assertEqual(eos["n_heldout"], 1)
        self.assertAlmostEqual(eos["candidate_vs_c2"]["heldout"]["net_recovery"], 3 / 7)
        candidate_vs_w0 = eos["candidate_vs_w0"]["heldout"]
        self.assertEqual(candidate_vs_w0["net_ci90"], [0.2, 0.2])
        self.assertEqual(candidate_vs_w0["relief_exceeds_repeat_floor"], 0)
        self.assertEqual(report["cells"]["think_close/target"]["n_heldout"], 1)

        partial = score.compare(panel, {0: ref[0]}, *visits, seals=seals, boots=40)
        self.assertEqual(partial["pending_reference_rows"], [1, 2])
        self.assertEqual(set(partial["cells"]), {"eos/target"})
        self.assertEqual(partial["cells"]["eos/target"]["n"], 1)
        self.assertEqual(partial["per_probe"]["floor"], [[1.0] * 4] * 3)

    def test_visits_must_match_sealed_arms_and_repeat_placement(self):
        panel = self.panel()
        ref = score.read_reference(panel, [self.reference(panel)])
        seals, (first, repeat, w0, candidate) = self.visits(panel)
        with self.assertRaisesRegex(score.Invalid, "arm's pack seal"):
            score.compare(panel, ref, first, repeat, candidate, w0, seals=seals)
        with self.assertRaisesRegex(score.Invalid, "arm's pack seal"):
            score.compare(panel, ref, first, repeat, first, candidate, seals=seals)
        with self.assertRaisesRegex(score.Invalid, "distinct sealed artifacts"):
            score.compare(panel, ref, first, repeat, w0, candidate, seals=[seals[0], *seals[:2]])
        with self.assertRaisesRegex(score.Invalid, "separate visit"):
            score.compare(panel, ref, first, first, w0, candidate, seals=seals)
        repeat["placement"]["replay"][3] += 1
        with self.assertRaisesRegex(score.Invalid, "realized expert placement"):
            score.compare(panel, ref, first, repeat, w0, candidate, seals=seals)

    def test_calibration_report_without_candidate(self):
        from max_profile import PACK_VERDICT_RECORD, SEALED_IMPORTANCE

        panel = self.panel()
        _, visits = self.visits(panel)
        manifest = self.root / "manifest.json"
        reference = self.root / "reference.json"
        out = self.root / "report.json"
        score.publish(manifest, self.manifest)
        ref = self.reference(panel)
        key = panel.probes[-1].key
        del ref["head"][key], ref["probes"][key]
        score.publish(reference, ref)
        paths = []
        for name in ("c2", "w0"):
            folder = self.root / name
            folder.mkdir()
            artifact = folder / "superset.ninfer"
            artifact.write_bytes(name.encode())
            record = folder / PACK_VERDICT_RECORD
            score.publish(
                record,
                {
                    "status": "PASS",
                    "supervised": True,
                    "importance": {"kind": SEALED_IMPORTANCE},
                    "artifact": score.stamp(artifact),
                },
            )
            verdict = folder / "verdict"
            os.link(record, verdict)
            paths.append(verdict)
        files = []
        for i, visit in enumerate(visits[:3]):
            _, (identity, visit["pack_seal"]) = score.pack_identity(paths[int(i == 2)])
            visit["stamp"][0] = identity["snapshot"] if i == 0 else score.pack_content(identity)
            path = self.root / f"visit-{i}.json"
            score.publish(path, visit)
            files.append(path)
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import engine_score as s; import sys; s.PRIVATE = s.Path(sys.argv.pop(1)); s.main()",
                self.root,
                "report",
                "--manifest",
                manifest,
                "--reference",
                reference,
                "--allow-missing-reference",
                "--c2-seal",
                paths[0],
                "--w0-seal",
                paths[1],
                "--c2-first",
                files[0],
                "--c2-repeat",
                files[1],
                "--w0",
                files[2],
                "--out",
                out,
            ],
            cwd=Path(score.__file__).parent,
            check=True,
        )
        result = score.read_json(out)
        self.assertEqual(set(result["visits"]), {"c2", "c2_repeat", "w0"})
        self.assertEqual(result["pending_reference_rows"], [2])
        self.assertEqual(result["per_probe"]["floor"], [[1.0] * 4] * 3)
        self.assertNotIn("candidate", result["cells"]["eos/target"])
        self.assertNotIn("candidate_vs_w0", result["cells"]["eos/target"])

    def test_c2_legacy_pack_needs_matching_published_numerics(self):
        from unittest.mock import patch

        from max_profile import PACK_VERDICT_RECORD, UNBOUND_PACK_SEAL_CAMPAIGN, VERDICT_RECORD

        campaign = self.root / UNBOUND_PACK_SEAL_CAMPAIGN
        pack = campaign / "step2"
        numerics = campaign / "step3-attempt-9"
        pack.mkdir(parents=True)
        numerics.mkdir()
        artifact = pack / "superset.ninfer"
        artifact.write_bytes(b"synthetic c2")
        record = pack / PACK_VERDICT_RECORD
        verdict = pack / "verdict"
        score.publish(record, {"status": "PASS", "supervised": True})
        os.link(record, verdict)
        with self.assertRaises(RuntimeError):
            score.pack_identity(verdict)
        tested = numerics / VERDICT_RECORD
        published = numerics / "verdict"
        receipt = {
            "status": "PASS",
            "artifact": {
                "sha256": "0" * 64,
                "snapshot": score.stamp(artifact),
            },
        }
        score.publish(tested, receipt)
        os.link(tested, published)
        with self.assertRaisesRegex(RuntimeError, "sealed content"):
            score.pack_identity(verdict)
        sha = score.hashlib.sha256(artifact.read_bytes()).hexdigest()
        receipt["artifact"]["sha256"] = sha
        tested.write_text(json.dumps(receipt))
        with patch("max_profile.C2_PACK_SHA256", sha):
            self.assertEqual(score.pack_identity(verdict)[1][0]["snapshot"], score.stamp(artifact))
            artifact.write_bytes(b"unrelated instance")
            with self.assertRaisesRegex(RuntimeError, "content changed"):
                score.pack_identity(verdict)

    def test_legacy_pack_digest_accepts_relocation_and_rejects_changed_content(self):
        from max_profile import (
            PACK_DIGEST,
            PACK_VERDICT_RECORD,
            SEALED_IMPORTANCE,
            seal_pack_digest,
        )

        pack = self.root / "step2"
        pack.mkdir()
        artifact = pack / "superset.ninfer"
        artifact.write_bytes(b"fixture")
        record = pack / PACK_VERDICT_RECORD
        verdict = pack / "verdict"
        record.write_text(
            json.dumps(
                {
                    "status": "PASS",
                    "supervised": True,
                    "importance": {"kind": SEALED_IMPORTANCE},
                    "artifact": score.stamp(artifact),
                }
            )
        )
        os.link(record, verdict)
        original = score.stamp(artifact)
        sha = score.hashlib.sha256(artifact.read_bytes()).hexdigest()
        score.publish(
            verdict.with_name(PACK_DIGEST),
            dict(
                verdict_sha256=score.hashlib.sha256(verdict.read_bytes()).hexdigest(),
                artifact=original,
                sha256=sha,
            ),
        )
        selected, sealed = score.pack_identity(verdict)
        self.assertEqual(selected, artifact)
        self.assertEqual(sealed[0], dict(size=7, sha256=sha, snapshot=original))
        artifact.rename(artifact.with_suffix(".old"))
        artifact.write_bytes(b"fixture")
        self.assertNotEqual(score.stamp(artifact), original)
        self.assertEqual(score.pack_identity(verdict), (selected, sealed))
        digest_path = verdict.with_name(PACK_DIGEST)
        digest_raw = digest_path.read_bytes()
        seal_pack_digest(self.root)
        self.assertEqual(digest_path.read_bytes(), digest_raw)
        artifact.write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "content changed"):
            score.pack_identity(verdict)

    def test_bootstrap_preserves_context_clusters_and_probe_weights(self):
        result = score.recovery([3, 9, 6], [0, 3, 6], [0, 0, 0], ["a", "a", "b"], boots=2000)
        self.assertEqual(result["net_recovery"], 0.5)
        self.assertEqual(result["net_ci90"], [0.0, 0.75])
        self.assertNotIn("net_recovery", score.recovery([3], [1], [3], ["a"], boots=40))

    def test_result_and_publication_checks(self):
        panel = self.panel()
        with self.assertRaisesRegex(score.Invalid, "group probe count"):
            score.receipt(
                panel,
                {
                    "full": [0, None, [[0, [[-1] * 4] * 2]]],
                    "replay": [0, None, [[0, [[-1] * 4]]]],
                },
                [],
                dry=True,
            )
        with self.assertRaisesRegex(score.Invalid, "invalid log probability"):
            score.validate_rows(panel, [[-1] * 4, [-1] * 4, [-1, -1, -1, math.nan]])
        path = self.root / "result.json"
        score.publish(path, [42])
        self.assertEqual(score.read_json(path), [42])
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        with self.assertRaises(FileExistsError):
            score.publish(path, [43])
        self.assertEqual(score.read_json(path), [42])


if __name__ == "__main__":
    unittest.main()
